//! Two Aside threads must be able to work at the same time: the engine keeps one for the GPU launch
//! (`aside_`) and one for the deferred CPU experts (`defer_aside_`), and posts to both within a layer.

use core::ffi::c_void;
use mk12_core::{mk12_aside_create, mk12_aside_destroy, mk12_aside_finish, mk12_aside_start};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct Shared {
    b_ran: AtomicBool,
    a_saw_b_ns: AtomicU64,
}

/// A: stays busy (never sleeps, never yields) until B has run, as a deferred-expert task stays busy
/// while the launch is posted. Gives up after 2 s so a regression fails instead of hanging.
extern "C" fn task_a(ctx: *mut c_void) {
    let s = unsafe { &*(ctx as *const Shared) };
    let t = Instant::now();
    while !s.b_ran.load(Ordering::Acquire) {
        if t.elapsed() > Duration::from_secs(2) {
            s.a_saw_b_ns.store(u64::MAX, Ordering::Release);
            return;
        }
        core::hint::spin_loop();
    }
    s.a_saw_b_ns.store(t.elapsed().as_nanos() as u64, Ordering::Release);
}

extern "C" fn task_b(ctx: *mut c_void) {
    let s = unsafe { &*(ctx as *const Shared) };
    s.b_ran.store(true, Ordering::Release);
}

#[test]
fn two_asides_run_their_tasks_concurrently() {
    let a = mk12_aside_create();
    let b = mk12_aside_create();
    let mut worst = 0u64;
    let mut total = 0u64;
    const ROUNDS: u64 = 200;
    for _ in 0..ROUNDS {
        let s = Shared { b_ran: AtomicBool::new(false), a_saw_b_ns: AtomicU64::new(0) };
        let ctx = &s as *const Shared as *mut c_void;
        unsafe {
            mk12_aside_start(a, task_a, ctx);
            mk12_aside_start(b, task_b, ctx);
            mk12_aside_finish(b);
            mk12_aside_finish(a);
        }
        let ns = s.a_saw_b_ns.load(Ordering::Acquire);
        assert_ne!(ns, u64::MAX, "the second aside never ran while the first was busy");
        worst = worst.max(ns);
        total += ns;
    }
    eprintln!(
        "aside overlap: second task seen after mean {:.1} us, worst {:.1} us",
        total as f64 / ROUNDS as f64 / 1e3,
        worst as f64 / 1e3
    );
    unsafe {
        mk12_aside_destroy(b);
        mk12_aside_destroy(a);
    }
}
