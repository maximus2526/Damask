//! What the four-row IQ4_XS kernel does per second, and whether a CPU expert is bound by the kernel or by memory.
//!
//!   cargo run --release --example dot_x4_bench -- [threads=12]
//!
//! One Qwen4 expert matrix is 512 rows of 2048 weights (1088 bytes a row in IQ4_XS, 0.53 MiB a matrix).
//!   hot    one matrix over and over: it stays in L2, so this is the kernel's own speed
//!   cold   256 MiB of matrices, each read once a pass: what a decode token sees, the weights come from RAM
//! Both are run on one thread and on `threads` threads at once. `cold` at N threads far below N times `cold` at
//! one thread means the memory bus is the limit, and a faster kernel would change nothing.

use std::time::Instant;

const N: i32 = 2048;
const ROW: usize = 8 * 136; // 8 super-blocks of BlockIQ4XS
const ROWS: usize = 512;
const MATRIX: usize = ROW * ROWS;

fn fill(buf: &mut [u8], mut s: u64) {
    for b in buf.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (s >> 56) as u8;
    }
}

/// Bytes of weights per second for `passes` passes over `weights` (a whole number of matrices).
fn run(weights: &[u8], act: &[u8], passes: usize) -> (f64, f32) {
    let mut sink = 0f32;
    let t = Instant::now();
    for _ in 0..passes {
        for m in weights.chunks_exact(MATRIX) {
            let mut out = [0f32; 4];
            for r in (0..ROWS).step_by(4) {
                unsafe {
                    mk12_core::mk12_dot_iq4_xs_q8_K_x4(N, out.as_mut_ptr(), m.as_ptr().add(r * ROW) as *const _, ROW, act.as_ptr() as *const _);
                }
                sink += out[0];
            }
        }
    }
    ((weights.len() * passes) as f64 / t.elapsed().as_secs_f64(), sink)
}

fn run_r4(weights_r4: &[u8], act: &[u8], passes: usize) -> (f64, f32) {
    let mut sink = 0f32;
    let nb = (N as usize) / 256;
    let t = Instant::now();
    for _ in 0..passes {
        for m in weights_r4.chunks_exact(MATRIX) {
            let mut out = [0f32; 4];
            for r in (0..ROWS).step_by(4) {
                unsafe {
                    mk12_core::dot_iq4_xs_r4_q8_k_x4(m.as_ptr().add(r * ROW), act.as_ptr(), nb, out.as_mut_ptr());
                }
                sink += out[0];
            }
        }
    }
    ((weights_r4.len() * passes) as f64 / t.elapsed().as_secs_f64(), sink)
}

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(12);
    let mut act = vec![0u8; 8 * 292]; // 8 blocks of BlockQ8K
    fill(&mut act, 7);
    for (name, matrices, passes) in [("hot ", 1usize, 2000usize), ("cold", 480, 4)] {
        let mut sets: Vec<Vec<u8>> = (0..threads).map(|_| vec![0u8; matrices * MATRIX]).collect();
        for (i, s) in sets.iter_mut().enumerate() {
            fill(s, 11 + i as u64);
        }
        let (one, _) = run(&sets[0], &act, passes);
        let t = Instant::now();
        std::thread::scope(|sc| {
            for s in &sets {
                let act = &act;
                sc.spawn(move || std::hint::black_box(run(s, act, passes)));
            }
        });
        let all = (threads * matrices * MATRIX * passes) as f64 / t.elapsed().as_secs_f64();
        let gib = (1u64 << 30) as f64;
        println!(
            "{name}  strided 1T {:6.2} GiB/s ({:5.1} us)   {threads}T {:6.2} GiB/s ({:.1}x)",
            one / gib,
            MATRIX as f64 / one * 1e6,
            all / gib,
            all / one
        );

        let mut r4_sets: Vec<Vec<u8>> = (0..threads).map(|_| vec![0u8; matrices * MATRIX]).collect();
        for (src_s, dst_s) in sets.iter().zip(r4_sets.iter_mut()) {
            for (src_m, dst_m) in src_s.chunks_exact(MATRIX).zip(dst_s.chunks_exact_mut(MATRIX)) {
                unsafe {
                    mk12_core::pack_iq4_xs_r4(dst_m.as_mut_ptr(), src_m.as_ptr(), ROWS, ROW);
                }
            }
        }
        let (one_r4, _) = run_r4(&r4_sets[0], &act, passes);
        let t_r4 = Instant::now();
        std::thread::scope(|sc| {
            for s in &r4_sets {
                let act = &act;
                sc.spawn(move || std::hint::black_box(run_r4(s, act, passes)));
            }
        });
        let all_r4 = (threads * matrices * MATRIX * passes) as f64 / t_r4.elapsed().as_secs_f64();
        println!(
            "{name}  _R4     1T {:6.2} GiB/s ({:5.1} us)   {threads}T {:6.2} GiB/s ({:.1}x)   delta {threads}T: {:+.2}%",
            one_r4 / gib,
            MATRIX as f64 / one_r4 * 1e6,
            all_r4 / gib,
            all_r4 / one_r4,
            (all_r4 - all) / all * 100.0
        );
    }
}
