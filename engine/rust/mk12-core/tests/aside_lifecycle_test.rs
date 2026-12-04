use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use mk12_core::{mk12_aside_create, mk12_aside_destroy, mk12_aside_finish, mk12_aside_start};

// ---------------------------------------------------------------------------
// 1. Null safety
// ---------------------------------------------------------------------------

struct SyncFallbackCtx {
    caller_tid: ThreadId,
    observed_tid: Option<ThreadId>,
    calls: usize,
    value: u64,
}

extern "C" fn sync_fallback_cb(ctx: *mut c_void) {
    let state = unsafe { &mut *(ctx as *mut SyncFallbackCtx) };
    state.observed_tid = Some(thread::current().id());
    state.calls += 1;
    state.value = state.value.wrapping_mul(31).wrapping_add(0x1234_5678);
}

extern "C" fn noop_null_ctx_cb(ctx: *mut c_void) {
    assert!(ctx.is_null(), "expected null ctx in noop_null_ctx_cb");
}

#[test]
fn test_null_safety() {
    unsafe {
        // Must be safe no-ops on null handles.
        mk12_aside_destroy(ptr::null_mut());
        mk12_aside_finish(ptr::null_mut());

        // Null aside handle must invoke callback synchronously on the calling thread.
        let mut ctx = SyncFallbackCtx {
            caller_tid: thread::current().id(),
            observed_tid: None,
            calls: 0,
            value: 7,
        };
        mk12_aside_start(
            ptr::null_mut(),
            sync_fallback_cb,
            (&mut ctx as *mut SyncFallbackCtx).cast::<c_void>(),
        );
        assert_eq!(ctx.calls, 1);
        assert_eq!(ctx.observed_tid, Some(ctx.caller_tid));
        assert_eq!(ctx.value, 7u64.wrapping_mul(31).wrapping_add(0x1234_5678));

        // Null aside + null ctx should also execute cleanly without dereferencing aside.
        mk12_aside_start(ptr::null_mut(), noop_null_ctx_cb, ptr::null_mut());
    }
}

// ---------------------------------------------------------------------------
// 2. Idempotent finish() when idle
// ---------------------------------------------------------------------------

struct CountCtx {
    runs: AtomicUsize,
    val: u64,
}

extern "C" fn count_cb(ctx: *mut c_void) {
    let c = unsafe { &mut *(ctx as *mut CountCtx) };
    c.runs.fetch_add(1, Ordering::SeqCst);
    c.val = c.val.wrapping_add(10);
}

#[test]
fn test_finish_idempotent_when_idle() {
    unsafe {
        let aside = mk12_aside_create();
        assert!(!aside.is_null());

        // Finish before any start() should return immediately without blocking.
        mk12_aside_finish(aside);
        mk12_aside_finish(aside);

        let mut ctx = CountCtx {
            runs: AtomicUsize::new(0),
            val: 5,
        };
        mk12_aside_start(aside, count_cb, (&mut ctx as *mut CountCtx).cast::<c_void>());

        // Consecutive finish() calls after a single start().
        mk12_aside_finish(aside);
        mk12_aside_finish(aside);
        mk12_aside_finish(aside);

        assert_eq!(ctx.runs.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.val, 15);

        // Start a second job after idle finishes and finish twice again.
        mk12_aside_start(aside, count_cb, (&mut ctx as *mut CountCtx).cast::<c_void>());
        mk12_aside_finish(aside);
        mk12_aside_finish(aside);

        assert_eq!(ctx.runs.load(Ordering::SeqCst), 2);
        assert_eq!(ctx.val, 25);

        mk12_aside_destroy(aside);
    }
}

// ---------------------------------------------------------------------------
// 3. Strict memory ordering & visibility (1,000 back-to-back iterations)
// ---------------------------------------------------------------------------

#[repr(C)]
struct NonAtomicPayload {
    step: u64,
    seed: u64,
    data: [u64; 8],
    checksum: u64,
    done_tag: u64,
}

extern "C" fn mutate_payload_cb(ctx: *mut c_void) {
    let p = unsafe { &mut *(ctx as *mut NonAtomicPayload) };
    let mut chk: u64 = 0x9E37_79B9_7F4A_7C15 ^ p.step ^ p.seed;
    for (i, slot) in p.data.iter_mut().enumerate() {
        let mutated = slot
            .wrapping_mul(6364136223846793005)
            .wrapping_add(p.step.wrapping_mul(17).wrapping_add(i as u64 + 1));
        *slot = mutated;
        chk = chk.rotate_left(7) ^ mutated;
    }
    p.checksum = chk;
    p.done_tag = p.step ^ 0xA5A5_5A5A_F00D_CAFE;
}

#[test]
fn test_strict_memory_ordering_1000_iterations() {
    unsafe {
        let aside = mk12_aside_create();
        assert!(!aside.is_null());

        let mut payload = NonAtomicPayload {
            step: 0,
            seed: 0,
            data: [0; 8],
            checksum: 0,
            done_tag: 0,
        };

        for step in 0u64..1000 {
            let seed = step.wrapping_mul(0xD1B5_4A32_D192_ED03).wrapping_add(1337);
            payload.step = step;
            payload.seed = seed;
            payload.checksum = 0;
            payload.done_tag = 0;
            for i in 0..8 {
                payload.data[i] = seed ^ ((i as u64).wrapping_mul(0x9E37_79B9));
            }

            // Compute expected result before worker mutates `payload`.
            let mut expected_chk: u64 = 0x9E37_79B9_7F4A_7C15 ^ step ^ seed;
            let mut expected_data = [0u64; 8];
            for i in 0..8 {
                let mutated = payload.data[i]
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(step.wrapping_mul(17).wrapping_add(i as u64 + 1));
                expected_data[i] = mutated;
                expected_chk = expected_chk.rotate_left(7) ^ mutated;
            }

            mk12_aside_start(
                aside,
                mutate_payload_cb,
                (&mut payload as *mut NonAtomicPayload).cast::<c_void>(),
            );
            mk12_aside_finish(aside);

            assert_eq!(
                payload.done_tag,
                step ^ 0xA5A5_5A5A_F00D_CAFE,
                "visibility failure on done_tag at step {step}"
            );
            assert_eq!(
                payload.data, expected_data,
                "visibility failure on data array at step {step}"
            );
            assert_eq!(
                payload.checksum, expected_chk,
                "visibility failure on checksum at step {step}"
            );
        }

        mk12_aside_destroy(aside);
    }
}

// ---------------------------------------------------------------------------
// 4. Implicit serialization on consecutive start() without intermediate finish()
// ---------------------------------------------------------------------------

const SEQ_STEPS: usize = 200;

struct SeqState {
    in_flight: AtomicBool,
    overlap_detected: AtomicBool,
    order_mismatch: AtomicBool,
    expected_step: UnsafeCell<usize>,
    acc_hash: UnsafeCell<u64>,
    completed: Vec<AtomicBool>,
}

// SAFETY: `expected_step` and `acc_hash` are only accessed by the single Aside worker thread
// while serialized, and read on main only after `mk12_aside_finish()`.
unsafe impl Sync for SeqState {}

struct SeqJobCtx {
    state: *const SeqState,
    step: usize,
}

fn mix_step_hash(prev: u64, step: usize) -> u64 {
    prev.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        .wrapping_add((step as u64).wrapping_mul(0x94D0_49BB_1331_11EB) ^ 0x517C_C1B7_2722_0A95)
}

extern "C" fn seq_job_cb(ctx: *mut c_void) {
    let job = unsafe { &*(ctx as *const SeqJobCtx) };
    let st = unsafe { &*job.state };

    if st.in_flight.swap(true, Ordering::SeqCst) {
        st.overlap_detected.store(true, Ordering::SeqCst);
    }

    unsafe {
        let cur = *st.expected_step.get();
        if cur != job.step {
            st.order_mismatch.store(true, Ordering::SeqCst);
        }

        // Occasionally hold the worker busy long enough for the main thread to race into
        // the next `mk12_aside_start()` call without an intermediate `finish()`.
        if job.step % 40 == 0 {
            thread::sleep(Duration::from_micros(600));
        }

        let prev = *st.acc_hash.get();
        *st.acc_hash.get() = mix_step_hash(prev, job.step);
        *st.expected_step.get() = cur + 1;
    }

    st.in_flight.store(false, Ordering::SeqCst);
    st.completed[job.step].store(true, Ordering::Release);
}

#[test]
fn test_implicit_serialization_consecutive_starts() {
    let mut completed = Vec::with_capacity(SEQ_STEPS);
    for _ in 0..SEQ_STEPS {
        completed.push(AtomicBool::new(false));
    }

    let state = SeqState {
        in_flight: AtomicBool::new(false),
        overlap_detected: AtomicBool::new(false),
        order_mismatch: AtomicBool::new(false),
        expected_step: UnsafeCell::new(0),
        acc_hash: UnsafeCell::new(0x1234_5678_9ABC_DEF0),
        completed,
    };

    let mut contexts: Vec<SeqJobCtx> = (0..SEQ_STEPS)
        .map(|step| SeqJobCtx {
            state: &state as *const SeqState,
            step,
        })
        .collect();

    let mut expected_hash = 0x1234_5678_9ABC_DEF0u64;
    for step in 0..SEQ_STEPS {
        expected_hash = mix_step_hash(expected_hash, step);
    }

    unsafe {
        let aside = mk12_aside_create();
        assert!(!aside.is_null());

        for step in 0..SEQ_STEPS {
            mk12_aside_start(
                aside,
                seq_job_cb,
                (&mut contexts[step] as *mut SeqJobCtx).cast::<c_void>(),
            );

            // `start(step)` calls `finish()` internally, so job `step - 1` must already be done.
            if step > 0 {
                assert!(
                    state.completed[step - 1].load(Ordering::Acquire),
                    "start({step}) returned before step {} completed",
                    step - 1
                );
            }
        }

        mk12_aside_finish(aside);

        assert!(
            !state.overlap_detected.load(Ordering::SeqCst),
            "concurrent overlap detected across consecutive mk12_aside_start calls"
        );
        assert!(
            !state.order_mismatch.load(Ordering::SeqCst),
            "out-of-order execution detected across consecutive mk12_aside_start calls"
        );
        assert_eq!(*state.expected_step.get(), SEQ_STEPS);
        assert_eq!(*state.acc_hash.get(), expected_hash);
        for (idx, flag) in state.completed.iter().enumerate() {
            assert!(flag.load(Ordering::Acquire), "step {idx} did not complete");
        }

        mk12_aside_destroy(aside);
    }
}

// ---------------------------------------------------------------------------
// 5. Sleep-then-wake condvar park/unpark (5 cycles x 8ms sleep)
// ---------------------------------------------------------------------------

struct WakeCycleCtx {
    cycle: u64,
    sum: u64,
    worker_tid: Option<ThreadId>,
}

extern "C" fn wake_cycle_cb(ctx: *mut c_void) {
    let c = unsafe { &mut *(ctx as *mut WakeCycleCtx) };
    c.worker_tid = Some(thread::current().id());
    c.sum = c.sum.wrapping_add(c.cycle.wrapping_mul(100).wrapping_add(1));
}

#[test]
fn test_sleep_then_wake_condvar_cycles() {
    let main_tid = thread::current().id();
    unsafe {
        let aside = mk12_aside_create();
        assert!(!aside.is_null());

        let mut ctx = WakeCycleCtx {
            cycle: 0,
            sum: 0,
            worker_tid: None,
        };

        let mut expected_sum = 0u64;
        for cycle in 1u64..=5 {
            ctx.cycle = cycle;
            ctx.worker_tid = None;

            mk12_aside_start(
                aside,
                wake_cycle_cb,
                (&mut ctx as *mut WakeCycleCtx).cast::<c_void>(),
            );
            mk12_aside_finish(aside);

            expected_sum = expected_sum.wrapping_add(cycle.wrapping_mul(100).wrapping_add(1));
            assert_eq!(ctx.sum, expected_sum, "wrong sum at cycle {cycle}");
            assert_ne!(
                ctx.worker_tid,
                Some(main_tid),
                "aside callback unexpectedly ran on main thread"
            );

            // Sleep 8ms (> ~450us Zen 3 spin window) so aside parks on its Condvar.
            thread::sleep(Duration::from_millis(8));
        }

        mk12_aside_destroy(aside);
    }
}

// ---------------------------------------------------------------------------
// 6. Overlap test (~2ms Aside job runs concurrently with main thread)
// ---------------------------------------------------------------------------

struct OverlapCtx {
    aside_started: AtomicBool,
    main_proceeded: AtomicBool,
    aside_saw_main_proceed: AtomicBool,
    aside_done: AtomicBool,
    result: AtomicU64,
}

extern "C" fn overlap_job_cb(ctx: *mut c_void) {
    let c = unsafe { &*(ctx as *const OverlapCtx) };
    c.aside_started.store(true, Ordering::Release);

    // Wait up to 500ms for main thread to prove it ran concurrently after mk12_aside_start.
    let deadline = Instant::now() + Duration::from_millis(500);
    while !c.main_proceeded.load(Ordering::Acquire) {
        if Instant::now() >= deadline {
            break;
        }
        thread::yield_now();
    }
    c.aside_saw_main_proceed
        .store(c.main_proceeded.load(Ordering::Acquire), Ordering::Release);

    // Perform ~2ms of work on the Aside thread.
    thread::sleep(Duration::from_millis(2));
    c.result.store(0xCAFE_BABE_1234_5678, Ordering::Release);
    c.aside_done.store(true, Ordering::Release);
}

#[test]
fn test_overlap_concurrent_execution() {
    let ctx = OverlapCtx {
        aside_started: AtomicBool::new(false),
        main_proceeded: AtomicBool::new(false),
        aside_saw_main_proceed: AtomicBool::new(false),
        aside_done: AtomicBool::new(false),
        result: AtomicU64::new(0),
    };

    unsafe {
        let aside = mk12_aside_create();
        assert!(!aside.is_null());

        mk12_aside_start(
            aside,
            overlap_job_cb,
            (&ctx as *const OverlapCtx as *mut OverlapCtx).cast::<c_void>(),
        );

        // Wait until Aside begins running while main is still before mk12_aside_finish().
        let deadline = Instant::now() + Duration::from_millis(500);
        while !ctx.aside_started.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "aside job did not start within 500ms"
            );
            thread::yield_now();
        }

        // Main thread performs work concurrently before calling mk12_aside_finish().
        let mut main_acc = 0u64;
        for i in 0..10_000u64 {
            main_acc = main_acc.wrapping_add(i.wrapping_mul(3));
        }
        assert_ne!(main_acc, 0);
        assert!(
            !ctx.aside_done.load(Ordering::Acquire),
            "aside job should still be in progress while main finishes concurrent work"
        );

        // Unblock the Aside job's 2ms sleep phase, then synchronize via mk12_aside_finish().
        ctx.main_proceeded.store(true, Ordering::Release);
        mk12_aside_finish(aside);

        assert!(
            ctx.aside_saw_main_proceed.load(Ordering::Acquire),
            "aside did not observe main thread proceeding concurrently"
        );
        assert!(ctx.aside_done.load(Ordering::Acquire));
        assert_eq!(ctx.result.load(Ordering::Acquire), 0xCAFE_BABE_1234_5678);

        mk12_aside_destroy(aside);
    }
}

// ---------------------------------------------------------------------------
// 7. Destroy while job is in-flight
// ---------------------------------------------------------------------------

struct DestroyInFlightCtx {
    executions: AtomicUsize,
    output: AtomicU64,
}

extern "C" fn inflight_destroy_cb(ctx: *mut c_void) {
    let c = unsafe { &*(ctx as *const DestroyInFlightCtx) };
    thread::sleep(Duration::from_millis(2));
    c.output.store(0xDEAD_BEEF_CAFE_F00D, Ordering::Release);
    c.executions.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn test_destroy_while_job_in_flight() {
    // Keep context alive via Arc past mk12_aside_destroy() so any thread access stays valid.
    let ctx = Arc::new(DestroyInFlightCtx {
        executions: AtomicUsize::new(0),
        output: AtomicU64::new(0),
    });

    unsafe {
        // Also verify immediate create + destroy with zero jobs.
        let empty = mk12_aside_create();
        assert!(!empty.is_null());
        mk12_aside_destroy(empty);

        // Start a ~2ms job and immediately destroy without calling mk12_aside_finish().
        let aside = mk12_aside_create();
        assert!(!aside.is_null());

        mk12_aside_start(
            aside,
            inflight_destroy_cb,
            (Arc::as_ptr(&ctx) as *mut DestroyInFlightCtx).cast::<c_void>(),
        );
        mk12_aside_destroy(aside);

        assert_eq!(
            ctx.output.load(Ordering::Acquire),
            0xDEAD_BEEF_CAFE_F00D,
            "in-flight job work was dropped during mk12_aside_destroy"
        );
        assert_eq!(
            ctx.executions.load(Ordering::SeqCst),
            1,
            "expected in-flight job to execute exactly once across mk12_aside_destroy"
        );
    }
}
