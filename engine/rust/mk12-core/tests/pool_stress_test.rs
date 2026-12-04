use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicUsize, Ordering};
use std::thread::{self, ThreadId};
use std::time::Duration;

use mk12_core::{mk12_pool_create, mk12_pool_destroy, mk12_pool_run, mk12_pool_threads};

struct ExactRunCtx {
    counts: *const AtomicU32,
    len: i32,
    sum: AtomicI64,
    oob_errors: AtomicUsize,
}

// SAFETY: `counts` points to an `AtomicU32` buffer valid for the duration of `mk12_pool_run`.
unsafe impl Sync for ExactRunCtx {}

extern "C" fn record_exact_cb(idx: i32, raw: *mut c_void) {
    let ctx = unsafe { &*(raw as *const ExactRunCtx) };
    if idx < 0 || idx >= ctx.len {
        ctx.oob_errors.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(ctx.counts, ctx.len as usize) };
    slice[idx as usize].fetch_add(1, Ordering::Relaxed);
    ctx.sum.fetch_add((idx as i64) + 1, Ordering::Relaxed);
}

fn verify_exact_run(
    mut run_fn: impl FnMut(i32, extern "C" fn(i32, *mut c_void), *mut c_void),
    n_tasks: i32,
    buf: &mut Vec<AtomicU32>,
    label: &str,
) {
    let active_len = if n_tasks > 0 { n_tasks as usize } else { 0 };
    if buf.len() < active_len {
        buf.resize_with(active_len, || AtomicU32::new(0));
    }
    for c in &buf[..active_len] {
        c.store(0, Ordering::Relaxed);
    }

    let ctx = ExactRunCtx {
        counts: if active_len > 0 {
            buf.as_ptr()
        } else {
            ptr::null()
        },
        len: if n_tasks > 0 { n_tasks } else { 0 },
        sum: AtomicI64::new(0),
        oob_errors: AtomicUsize::new(0),
    };

    run_fn(
        n_tasks,
        record_exact_cb,
        &ctx as *const ExactRunCtx as *mut c_void,
    );

    assert_eq!(
        ctx.oob_errors.load(Ordering::SeqCst),
        0,
        "{label}: unexpected out-of-bounds or spurious task invocation for n_tasks={n_tasks}"
    );

    if n_tasks <= 0 {
        assert_eq!(
            ctx.sum.load(Ordering::SeqCst),
            0,
            "{label}: non-positive n_tasks={n_tasks} must execute 0 tasks"
        );
        return;
    }

    let n = n_tasks as i64;
    let expected_sum = n * (n + 1) / 2;
    assert_eq!(
        ctx.sum.load(Ordering::SeqCst),
        expected_sum,
        "{label}: sum mismatch for n_tasks={n_tasks}"
    );
    for (idx, counter) in buf[..active_len].iter().enumerate() {
        assert_eq!(
            counter.load(Ordering::SeqCst),
            1,
            "{label}: task index {idx} did not execute exactly once (n_tasks={n_tasks})"
        );
    }
}

#[test]
fn test_thread_count_clamping_and_null_safety() {
    assert_eq!(unsafe { mk12_pool_threads(ptr::null()) }, 1);
    unsafe { mk12_pool_destroy(ptr::null_mut()) };

    let cases = [
        (i32::MIN, 12),
        (-5, 12),
        (0, 12),
        (1, 1),
        (4, 4),
        (12, 12),
        (24, 24),
        (25, 24),
        (64, 24),
    ];

    for (requested, expected) in cases {
        let pool = mk12_pool_create(requested);
        assert!(
            !pool.is_null(),
            "mk12_pool_create({requested}) returned null"
        );
        let actual = unsafe { mk12_pool_threads(pool) };
        assert_eq!(
            actual, expected,
            "requested={requested}: expected {expected} threads, got {actual}"
        );
        unsafe { mk12_pool_destroy(pool) };
    }
}

#[test]
fn test_null_pool_runs_sequentially_on_caller() {
    struct SeqCtx {
        caller_thread: ThreadId,
        order: Vec<i32>,
        wrong_thread: usize,
    }

    extern "C" fn record_seq_cb(idx: i32, raw: *mut c_void) {
        let ctx = unsafe { &mut *(raw as *mut SeqCtx) };
        if thread::current().id() != ctx.caller_thread {
            ctx.wrong_thread += 1;
        }
        ctx.order.push(idx);
    }

    for n_tasks in [-3, 0, 1, 2, 11, 64] {
        let mut ctx = SeqCtx {
            caller_thread: thread::current().id(),
            order: Vec::new(),
            wrong_thread: 0,
        };
        unsafe {
            mk12_pool_run(
                ptr::null_mut(),
                n_tasks,
                record_seq_cb,
                &mut ctx as *mut SeqCtx as *mut c_void,
            );
        }
        assert_eq!(
            ctx.wrong_thread, 0,
            "null pool must run on caller thread (n_tasks={n_tasks})"
        );
        let expected: Vec<i32> = if n_tasks > 0 {
            (0..n_tasks).collect()
        } else {
            Vec::new()
        };
        assert_eq!(
            ctx.order, expected,
            "null pool must execute 0..{n_tasks} sequentially"
        );
    }
}

#[test]
fn test_edge_task_counts_exact_single_execution() {
    let edge_counts = [-3, 0, 1, 2, 7, 11, 12, 13, 128, 1024];
    let mut buf = Vec::new();

    for threads in [1, 4, 12] {
        let pool = mk12_pool_create(threads);
        assert!(!pool.is_null());
        for &n_tasks in &edge_counts {
            verify_exact_run(
                |n, cb, ctx| unsafe { mk12_pool_run(pool, n, cb, ctx) },
                n_tasks,
                &mut buf,
                &format!("threads={threads}"),
            );
        }
        unsafe { mk12_pool_destroy(pool) };
    }
}

#[test]
fn test_500_wave_high_frequency_stress_12_threads() {
    let pool = mk12_pool_create(12);
    assert_eq!(unsafe { mk12_pool_threads(pool) }, 12);

    let batch_schedule = [
        1, 2, 3, 7, 11, 12, 13, 24, 31, 64, 95, 128, 255, 256, 512, 1024,
    ];
    let mut buf = Vec::with_capacity(1024);

    for wave in 0..500usize {
        let n_tasks = batch_schedule[(wave * 7 + 3) % batch_schedule.len()];
        verify_exact_run(
            |n, cb, ctx| unsafe { mk12_pool_run(pool, n, cb, ctx) },
            n_tasks,
            &mut buf,
            &format!("wave={wave}"),
        );
    }

    unsafe { mk12_pool_destroy(pool) };
}

#[test]
fn test_idle_sleep_wake_transitions() {
    let pool = mk12_pool_create(12);
    assert_eq!(unsafe { mk12_pool_threads(pool) }, 12);

    let mut buf = Vec::new();
    let cycle_sizes = [12, 128, 13, 512, 64, 256];

    for (cycle, &n_tasks) in cycle_sizes.iter().enumerate() {
        verify_exact_run(
            |n, cb, ctx| unsafe { mk12_pool_run(pool, n, cb, ctx) },
            n_tasks,
            &mut buf,
            &format!("wake_cycle={cycle}"),
        );
        if cycle + 1 < cycle_sizes.len() {
            // Sleep 8ms so workers exhaust ZEN3_SPINS_BEFORE_SLEEP (~350-450 us) and park on condvar.
            thread::sleep(Duration::from_millis(8));
        }
    }

    // Also verify clean destroy while workers are parked on condvar.
    thread::sleep(Duration::from_millis(8));
    unsafe { mk12_pool_destroy(pool) };
}

#[test]
fn test_repeated_create_destroy_lifecycle() {
    let thread_counts = [1, 4, 12, 0, -5, 24, 8, 12, 2, 64];
    let mut buf = Vec::new();

    for (iter, &req) in thread_counts.iter().enumerate() {
        let pool = mk12_pool_create(req);
        assert!(!pool.is_null(), "iter={iter}: mk12_pool_create returned null");
        let actual = unsafe { mk12_pool_threads(pool) };
        let expected = if req <= 0 { 12 } else { req.clamp(1, 24) };
        assert_eq!(actual, expected, "iter={iter}: thread count mismatch");

        // Exercise both immediate destroy (even iters) and work-then-destroy (odd iters).
        if iter % 2 == 1 {
            verify_exact_run(
                |n, cb, ctx| unsafe { mk12_pool_run(pool, n, cb, ctx) },
                64,
                &mut buf,
                &format!("lifecycle_iter={iter}"),
            );
        }
        unsafe { mk12_pool_destroy(pool) };
    }
}

#[test]
fn test_nested_pool_run_does_not_deadlock() {
    struct SyncPtr<T>(*mut T);
    unsafe impl<T> Send for SyncPtr<T> {}
    unsafe impl<T> Sync for SyncPtr<T> {}

    struct OuterCtx<'a> {
        run_inner: &'a (dyn Fn(i32, extern "C" fn(i32, *mut c_void), *mut c_void) + Sync),
        inner_total: AtomicUsize,
    }

    extern "C" fn inner_cb(_idx: i32, raw: *mut c_void) {
        let total = unsafe { &*(raw as *const AtomicUsize) };
        total.fetch_add(1, Ordering::Relaxed);
    }

    extern "C" fn outer_cb(_idx: i32, raw: *mut c_void) {
        let ctx = unsafe { &*(raw as *const OuterCtx<'_>) };
        (ctx.run_inner)(
            5,
            inner_cb,
            &ctx.inner_total as *const AtomicUsize as *mut c_void,
        );
    }

    let pool = mk12_pool_create(4);
    let sync_pool = SyncPtr(pool);
    let runner = |n, cb, ctx| {
        let p = &sync_pool;
        unsafe { mk12_pool_run(p.0, n, cb, ctx) }
    };
    let ctx = OuterCtx {
        run_inner: &runner,
        inner_total: AtomicUsize::new(0),
    };
    unsafe {
        mk12_pool_run(pool, 16, outer_cb, &ctx as *const OuterCtx as *mut c_void);
    }
    assert_eq!(ctx.inner_total.load(Ordering::SeqCst), 16 * 5);
    unsafe { mk12_pool_destroy(pool) };
}
