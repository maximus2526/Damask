//! Zen 3 (AMD Ryzen 9 5900X) 12-core physical CCD-pinned lock-free worker pool.
//!
//! Why this beats the generic C++ pool on a Ryzen 9 5900X (12C/24T, 2x6-core CCDs):
//! 1. Pins each worker 1-to-1 to a physical core (even logical IDs 0, 2, 4, ..., 22 on Windows
//!    SMT-2 topology), avoiding SMT AVX2/FMA port contention and Windows thread migration across CCDs.
//! 2. Raises worker thread priority to ABOVE_NORMAL instead of lowering it (eliminates scheduler
//!    stalls during short GPU-to-CPU MoE handoffs).
//! 3. Zero `std::function`, zero heap allocation, zero mutex on dispatch; cache-line padded atomics
//!    (`#[repr(align(64))]`) + adaptive Zen 3 `pause` spin (~350 us) so workers stay hot between
//!    consecutive Qwen4 layers without Windows WaitOnAddress kernel wakeups.

use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub type Mk12TaskFn = extern "C" fn(i32, *mut c_void);

/// ~350-450 us on Zen 3 @ 4.5-4.8 GHz (`pause` is ~65 cycles on Zen 3).
/// Keeps workers hot between RTX 5070 layer gaps (~100-300 us) while sleeping cleanly between prompts.
const ZEN3_SPINS_BEFORE_SLEEP: u32 = 28_000;

/// Set while a pool that pins its threads to the physical cores is alive. A second pool made
/// meanwhile (the engine's four staging threads next to its twelve workers) would pin its own
/// threads to the same logical CPUs, where two spinning ABOVE_NORMAL threads take turns by time
/// slice: it leaves its threads to the scheduler instead.
static POOL_OWNS_CORES: AtomicBool = AtomicBool::new(false);

/// Bit k set: a live Aside is pinned to logical CPU 2k + 1. Each Aside gets a CPU of its own.
static ASIDE_SLOTS: AtomicU32 = AtomicU32::new(0);
const ASIDE_SLOT_COUNT: u32 = 12;

fn aside_slot_claim() -> Option<u32> {
    let all = (1u32 << ASIDE_SLOT_COUNT) - 1;
    let mut cur = ASIDE_SLOTS.load(Ordering::Relaxed);
    loop {
        let free = !cur & all;
        if free == 0 {
            return None;
        }
        let k = free.trailing_zeros();
        match ASIDE_SLOTS.compare_exchange_weak(cur, cur | (1 << k), Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return Some(k),
            Err(now) => cur = now,
        }
    }
}

thread_local! {
    static IN_POOL_TASK: Cell<bool> = const { Cell::new(false) };
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct Batch {
    cb: Mk12TaskFn,
    ctx: *mut c_void,
    n: i32,
    mid: i32,
    ccd0_next: CachePadded<AtomicI32>,
    ccd1_next: CachePadded<AtomicI32>,
    left: CachePadded<AtomicI32>,
}

// SAFETY: Batch is only read while `run()` blocks until `left == 0` and all workers clear `busy`.
unsafe impl Sync for Batch {}

struct Shared {
    cur: CachePadded<AtomicPtr<Batch>>,
    posted: CachePadded<AtomicU32>,
    sleepers: CachePadded<AtomicI32>,
    quit: AtomicBool,
    busy: Vec<CachePadded<AtomicBool>>,
    wake_mu: Mutex<u32>,
    wake_cv: Condvar,
}

pub struct Mk12Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Serializes concurrent callers (safety guard; single-GPU Qwen4 is single-caller in practice).
    call_lock: Mutex<()>,
    n_threads: i32,
    pinned: bool, // this pool holds POOL_OWNS_CORES
    ccd_split: bool,
}

#[inline(always)]
fn cpu_pause() {
    #[cfg(target_arch = "x86_64")]
    core::arch::x86_64::_mm_pause();
    #[cfg(not(target_arch = "x86_64"))]
    core::hint::spin_loop();
}

#[cfg(windows)]
mod win_affinity {
    use std::ffi::c_void;

    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessAffinityMask(
            h_process: *mut c_void,
            lp_process_affinity_mask: *mut usize,
            lp_system_affinity_mask: *mut usize,
        ) -> i32;
        fn SetThreadAffinityMask(h_thread: *mut c_void, dw_thread_affinity_mask: usize) -> usize;
        fn SetThreadPriority(h_thread: *mut c_void, n_priority: i32) -> i32;
    }

    /// Pin current thread to an explicit Windows logical CPU index and raise priority to ABOVE_NORMAL.
    pub fn configure_zen3_logical(logical_cpu: usize) {
        unsafe {
            let thread = GetCurrentThread();
            let _ = SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
            let mut proc_mask: usize = 0;
            let mut sys_mask: usize = 0;
            if GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask) != 0 {
                let bit = 1usize.checked_shl(logical_cpu as u32).unwrap_or(0);
                if (proc_mask & bit) != 0 {
                    let _ = SetThreadAffinityMask(thread, bit);
                }
            }
        }
    }

    /// Pin current thread to physical core `core_idx` (even logical CPU `2 * core_idx` on Zen 3 SMT-2)
    /// if allowed by the process affinity mask, and raise thread priority to ABOVE_NORMAL.
    pub fn configure_zen3_worker(core_idx: usize) {
        unsafe {
            let thread = GetCurrentThread();
            let _ = SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);

            let mut proc_mask: usize = 0;
            let mut sys_mask: usize = 0;
            if GetProcessAffinityMask(GetCurrentProcess(), &mut proc_mask, &mut sys_mask) != 0
                && proc_mask != 0
            {
                // Workers 0..11 take the even logical CPU IDs (physical cores 0..11 on Ryzen 9 5900X:
                // CCD0 = 0,2,4,6,8,10; CCD1 = 12,14,16,18,20,22). Workers 12.. take the SMT siblings
                // 3,5,..,23 (1 is an Aside's), so no two workers ever share a logical CPU.
                let logical = if core_idx < 12 { 2 * core_idx } else { 2 * (core_idx - 12) + 3 };
                let preferred_bit = 1usize.checked_shl(logical as u32).unwrap_or(0);
                if (proc_mask & preferred_bit) != 0 {
                    let _ = SetThreadAffinityMask(thread, preferred_bit);
                }
                // A CPU the process may not use: the thread stays unpinned. Picking the n-th allowed
                // CPU instead put two hard-pinned spinning workers on one logical CPU.
            }
        }
    }

    /// ABOVE_NORMAL priority without an affinity: for threads that must not share a pinned CPU.
    pub fn raise_priority() {
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

#[cfg(not(windows))]
mod win_affinity {
    pub fn configure_zen3_worker(_core_idx: usize) {}
    pub fn configure_zen3_logical(_logical_cpu: usize) {}
    pub fn raise_priority() {}
}

#[inline]
fn drain_range(b: &Batch, cursor: &AtomicI32, end: i32) -> i32 {
    let mut ran: i32 = 0;
    loop {
        if cursor.load(Ordering::Relaxed) >= end {
            break;
        }
        let i = cursor.fetch_add(1, Ordering::Relaxed);
        if i >= end {
            break;
        }
        IN_POOL_TASK.with(|c| c.set(true));
        (b.cb)(i, b.ctx);
        IN_POOL_TASK.with(|c| c.set(false));
        ran += 1;
    }
    ran
}

#[inline]
fn drain_batch(b: &Batch, ccd: usize) -> bool {
    let (own_next, own_end, other_next, other_end) = if ccd == 0 {
        (&b.ccd0_next.0, b.mid, &b.ccd1_next.0, b.n)
    } else {
        (&b.ccd1_next.0, b.n, &b.ccd0_next.0, b.mid)
    };
    let ran = drain_range(b, own_next, own_end) + drain_range(b, other_next, other_end);
    if ran > 0 {
        b.left.0.fetch_sub(ran, Ordering::Release);
        true
    } else {
        false
    }
}

impl Mk12Pool {
    pub fn new(requested_threads: i32) -> Self {
        // Default to 12 physical cores on Ryzen 9 5900X.
        let n_threads = if requested_threads <= 0 {
            12
        } else {
            requested_threads.clamp(1, 24)
        };
        let n_workers = (n_threads - 1) as usize;

        let mut busy = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            busy.push(CachePadded(AtomicBool::new(false)));
        }

        let shared = Arc::new(Shared {
            cur: CachePadded(AtomicPtr::new(ptr::null_mut())),
            posted: CachePadded(AtomicU32::new(0)),
            sleepers: CachePadded(AtomicI32::new(0)),
            quit: AtomicBool::new(false),
            busy,
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
        });

        // The first live pool pins its threads, and its caller to physical core 0 (CCD0).
        let pinned = POOL_OWNS_CORES
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok();
        if pinned {
            win_affinity::configure_zen3_worker(0);
        }

        let mut workers = Vec::with_capacity(n_workers);
        for idx in 0..n_workers {
            let s = Arc::clone(&shared);
            let core_idx = idx + 1; // Physical cores 1..11 (CCD0: 1..5, CCD1: 6..11)
            let handle = thread::Builder::new()
                .name(format!("mk12-w{}", core_idx))
                .spawn(move || worker_loop(s, idx, core_idx, pinned))
                .expect("mk12-core: failed to spawn worker thread");
            workers.push(handle);
        }

        let ccd_split = n_threads > 6
            && std::env::var("STRATA_POOL_CCD").map(|v| v != "0").unwrap_or(true);

        Self {
            shared,
            workers,
            call_lock: Mutex::new(()),
            n_threads,
            pinned,
            ccd_split,
        }
    }

    #[inline]
    pub fn threads(&self) -> i32 {
        self.n_threads
    }

    pub fn run(&self, n: i32, cb: Mk12TaskFn, ctx: *mut c_void) {
        if n <= 0 {
            return;
        }
        let nested = IN_POOL_TASK.with(|c| c.get());
        if n == 1 || self.workers.is_empty() || nested {
            for i in 0..n {
                cb(i, ctx);
            }
            return;
        }

        let _guard = self.call_lock.lock().unwrap();

        let mid = if self.ccd_split && n >= 4 {
            ((n as i64 * 6) / self.n_threads as i64).clamp(1, (n - 1) as i64) as i32
        } else {
            n
        };
        let mut batch = Batch {
            cb,
            ctx,
            n,
            mid,
            ccd0_next: CachePadded(AtomicI32::new(0)),
            ccd1_next: CachePadded(AtomicI32::new(mid)),
            left: CachePadded(AtomicI32::new(n)),
        };

        let batch_ptr: *mut Batch = &mut batch;
        self.shared.cur.0.store(batch_ptr, Ordering::SeqCst);
        let gen = self.shared.posted.0.fetch_add(1, Ordering::SeqCst).wrapping_add(1);

        if self.shared.sleepers.0.load(Ordering::SeqCst) > 0 {
            let mut g = self.shared.wake_mu.lock().unwrap();
            *g = gen;
            self.shared.wake_cv.notify_all();
        }

        // Calling thread (pinned on core 0, CCD0) participates directly.
        drain_batch(&batch, 0);

        // Tear down batch pointer and wait until all tasks finish and no worker holds `batch_ptr`.
        self.shared.cur.0.store(ptr::null_mut(), Ordering::SeqCst);
        while batch.left.0.load(Ordering::Acquire) != 0 {
            cpu_pause();
        }
        for b in &self.shared.busy {
            while b.0.load(Ordering::SeqCst) {
                cpu_pause();
            }
        }
    }
}

impl Drop for Mk12Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::SeqCst);
        let gen = self.shared.posted.0.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        {
            let mut g = self.shared.wake_mu.lock().unwrap();
            *g = gen;
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        if self.pinned {
            POOL_OWNS_CORES.store(false, Ordering::Release);
        }
    }
}

fn worker_loop(shared: Arc<Shared>, idx: usize, core_idx: usize, pinned: bool) {
    if pinned {
        win_affinity::configure_zen3_worker(core_idx);
    } else {
        win_affinity::raise_priority();
    }
    let phys_core = if core_idx < 12 { core_idx } else { core_idx - 11 };
    let ccd = usize::from(phys_core >= 6);
    let busy = &shared.busy[idx].0;
    let mut seen = shared.posted.0.load(Ordering::Acquire);
    let mut idle: u32 = 0;

    while !shared.quit.load(Ordering::Relaxed) {
        let now = shared.posted.0.load(Ordering::Acquire);
        if now != seen {
            let mut ran = false;
            if !shared.cur.0.load(Ordering::Acquire).is_null() {
                busy.store(true, Ordering::SeqCst);
                let ptr = shared.cur.0.load(Ordering::SeqCst);
                if !ptr.is_null() {
                    // SAFETY: `busy == true` guarantees `run()` will not drop `Batch` until `busy = false`.
                    ran = drain_batch(unsafe { &*ptr }, ccd);
                }
                busy.store(false, Ordering::Release);
            }
            if ran {
                idle = 0;
                continue;
            }
            seen = now;
        }

        idle += 1;
        if idle < ZEN3_SPINS_BEFORE_SLEEP {
            cpu_pause();
            continue;
        }

        shared.sleepers.0.fetch_add(1, Ordering::SeqCst);
        {
            let mut g = shared.wake_mu.lock().unwrap();
            while !shared.quit.load(Ordering::SeqCst)
                && shared.posted.0.load(Ordering::SeqCst) == seen
            {
                g = shared.wake_cv.wait(g).unwrap();
            }
        }
        shared.sleepers.0.fetch_sub(1, Ordering::SeqCst);
        idle = 0;
    }
}

// ============================================================================
// Zen 3 High-Priority Pinned Aside Thread (for --defer-rank 4 GPU/CPU overlap)
// ============================================================================

pub type Mk12VoidFn = extern "C" fn(*mut c_void);

struct AsideShared {
    cb: AtomicPtr<c_void>,
    ctx: AtomicPtr<c_void>,
    posted: CachePadded<AtomicU32>,
    done: CachePadded<AtomicU32>,
    sleeping: AtomicBool,
    quit: AtomicBool,
    wake_mu: Mutex<u32>,
    wake_cv: Condvar,
}

pub struct Mk12Aside {
    shared: Arc<AsideShared>,
    th: Option<JoinHandle<()>>,
    slot: Option<u32>,
}

impl Mk12Aside {
    pub fn new() -> Self {
        let shared = Arc::new(AsideShared {
            cb: AtomicPtr::new(ptr::null_mut()),
            ctx: AtomicPtr::new(ptr::null_mut()),
            posted: CachePadded(AtomicU32::new(0)),
            done: CachePadded(AtomicU32::new(0)),
            sleeping: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
        });
        let s = Arc::clone(&shared);
        // A logical CPU of its own for each live Aside: 1 (the SMT sibling of core 0), then 3, 5, ...
        // The engine keeps two (the GPU launch and the deferred CPU experts) and posts to both within
        // a layer: pinned to the same CPU, the launch waited for the deferred experts to finish.
        let slot = aside_slot_claim();
        let th = thread::Builder::new()
            .name("mk12-aside".to_string())
            .spawn(move || {
                // ABOVE_NORMAL priority so the coordination never waits on the Windows background scheduler.
                match slot {
                    Some(k) => win_affinity::configure_zen3_logical((2 * k + 1) as usize),
                    None => win_affinity::raise_priority(),
                }
                let mut seen: u32 = 0;
                let mut idle: u32 = 0;
                while !s.quit.load(Ordering::Acquire) {
                    let now = s.posted.0.load(Ordering::Acquire);
                    if now != seen {
                        seen = now;
                        if s.quit.load(Ordering::Acquire) {
                            break;
                        }
                        let fptr = s.cb.load(Ordering::Relaxed);
                        let cptr = s.ctx.load(Ordering::Relaxed);
                        if !fptr.is_null() {
                            let f: Mk12VoidFn = unsafe { core::mem::transmute(fptr) };
                            f(cptr);
                        }
                        s.done.0.store(now, Ordering::Release);
                        idle = 0;
                        continue;
                    }
                    idle += 1;
                    if idle < ZEN3_SPINS_BEFORE_SLEEP {
                        cpu_pause();
                        continue;
                    }
                    s.sleeping.store(true, Ordering::SeqCst);
                    {
                        let mut g = s.wake_mu.lock().unwrap();
                        while !s.quit.load(Ordering::SeqCst)
                            && s.posted.0.load(Ordering::SeqCst) == seen
                        {
                            g = s.wake_cv.wait(g).unwrap();
                        }
                    }
                    s.sleeping.store(false, Ordering::SeqCst);
                    idle = 0;
                }
            })
            .expect("mk12-core: failed to spawn aside thread");
        Self { shared, th: Some(th), slot }
    }

    #[inline]
    pub fn finish(&self) {
        let want = self.shared.posted.0.load(Ordering::Relaxed);
        while self.shared.done.0.load(Ordering::Acquire) != want {
            cpu_pause();
        }
    }

    #[inline]
    pub fn start(&self, cb: Mk12VoidFn, ctx: *mut c_void) {
        self.finish();
        self.shared.cb.store(cb as *mut c_void, Ordering::Relaxed);
        self.shared.ctx.store(ctx, Ordering::Relaxed);
        let gen = self.shared.posted.0.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        if self.shared.sleeping.load(Ordering::SeqCst) {
            let mut g = self.shared.wake_mu.lock().unwrap();
            *g = gen;
            self.shared.wake_cv.notify_one();
        }
    }
}

impl Drop for Mk12Aside {
    fn drop(&mut self) {
        self.finish();
        self.shared.cb.store(ptr::null_mut(), Ordering::Relaxed);
        self.shared.ctx.store(ptr::null_mut(), Ordering::Relaxed);
        self.shared.quit.store(true, Ordering::SeqCst);
        let gen = self.shared.posted.0.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        {
            let mut g = self.shared.wake_mu.lock().unwrap();
            *g = gen;
            self.shared.wake_cv.notify_one();
        }
        if let Some(h) = self.th.take() {
            let _ = h.join();
        }
        if let Some(k) = self.slot.take() {
            ASIDE_SLOTS.fetch_and(!(1 << k), Ordering::AcqRel);
        }
    }
}
