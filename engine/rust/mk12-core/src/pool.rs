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

thread_local! {
    static IN_POOL_TASK: Cell<bool> = const { Cell::new(false) };
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct Batch {
    cb: Mk12TaskFn,
    ctx: *mut c_void,
    n: i32,
    next: CachePadded<AtomicI32>,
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
                // Prefer even logical CPU IDs (physical cores 0..11 on Ryzen 9 5900X:
                // CCD0 = 0,2,4,6,8,10; CCD1 = 12,14,16,18,20,22).
                let preferred_bit = 1usize.checked_shl((core_idx * 2) as u32).unwrap_or(0);
                if (proc_mask & preferred_bit) != 0 {
                    let _ = SetThreadAffinityMask(thread, preferred_bit);
                    return;
                }
                // Fallback: pick the core_idx-th set bit in proc_mask.
                let mut rem = core_idx;
                let mut m = proc_mask;
                while m != 0 {
                    let bit = m & m.wrapping_neg();
                    if rem == 0 {
                        let _ = SetThreadAffinityMask(thread, bit);
                        return;
                    }
                    rem -= 1;
                    m ^= bit;
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod win_affinity {
    pub fn configure_zen3_worker(_core_idx: usize) {}
    pub fn configure_zen3_logical(_logical_cpu: usize) {}
}

#[inline]
fn drain_batch(b: &Batch) -> bool {
    let mut ran: i32 = 0;
    loop {
        if b.next.0.load(Ordering::Relaxed) >= b.n {
            break;
        }
        let i = b.next.0.fetch_add(1, Ordering::Relaxed);
        if i >= b.n {
            break;
        }
        IN_POOL_TASK.with(|c| c.set(true));
        (b.cb)(i, b.ctx);
        IN_POOL_TASK.with(|c| c.set(false));
        ran += 1;
    }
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

        // Pin caller thread to physical core 0 (CCD0) as well when pool is created.
        win_affinity::configure_zen3_worker(0);

        let mut workers = Vec::with_capacity(n_workers);
        for idx in 0..n_workers {
            let s = Arc::clone(&shared);
            let core_idx = idx + 1; // Physical cores 1..11 (CCD0: 1..5, CCD1: 6..11)
            let handle = thread::Builder::new()
                .name(format!("mk12-w{}", core_idx))
                .spawn(move || worker_loop(s, idx, core_idx))
                .expect("mk12-core: failed to spawn worker thread");
            workers.push(handle);
        }

        Self {
            shared,
            workers,
            call_lock: Mutex::new(()),
            n_threads,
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

        let mut batch = Batch {
            cb,
            ctx,
            n,
            next: CachePadded(AtomicI32::new(0)),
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

        // Calling thread (pinned on core 0) participates directly.
        drain_batch(&batch);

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
    }
}

fn worker_loop(shared: Arc<Shared>, idx: usize, core_idx: usize) {
    win_affinity::configure_zen3_worker(core_idx);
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
                    ran = drain_batch(unsafe { &*ptr });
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
        let th = thread::Builder::new()
            .name("mk12-aside".to_string())
            .spawn(move || {
                // Pin Aside to SMT sibling of core 0 (logical CPU 1 on CCD0) with ABOVE_NORMAL priority
                // so deferred CPU MoE coordination never waits on Windows background scheduler.
                win_affinity::configure_zen3_logical(1);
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
        Self { shared, th: Some(th) }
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
    }
}
