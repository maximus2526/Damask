//! Measures what a decode token pays to bring its PLE rows into memory, on the real mapped table.
//!
//!   cargo run --release --example ple_pagein -- <Qwen4-...-00002-of-00002.gguf> [tokens=300]
//!
//! Each "token" is 16 random 72-byte rows of the mapped file, as `Qwen4::prepare_ple()` reads them:
//!   serial      the rows touched one after another (a hard page fault each when the page is not in memory)
//!   prefetch    `mk12_ple_prefetch_rows` first (one PrefetchVirtualMemory call), then the same touches
//!   resident    the prefetch call alone on pages that are already in memory: its cost when there is nothing to do
//! Random rows of an 11.5 GiB table are almost never in memory, so `serial` and `prefetch` are the cold cost.
//! Run it on an idle machine: other disk traffic stretches every figure.

#[cfg(windows)]
mod win {
    use core::ffi::c_void;
    use mk12_core::mk12_ple_prefetch_rows;
    use std::time::Instant;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(name: *const u16, access: u32, share: u32, sa: *mut c_void, disp: u32, flags: u32, tmpl: *mut c_void) -> *mut c_void;
        fn CreateFileMappingW(file: *mut c_void, sa: *mut c_void, protect: u32, hi: u32, lo: u32, name: *const u16) -> *mut c_void;
        fn MapViewOfFile(map: *mut c_void, access: u32, hi: u32, lo: u32, bytes: usize) -> *mut u8;
        fn GetFileSizeEx(file: *mut c_void, size: *mut i64) -> i32;
        fn UnmapViewOfFile(base: *const u8) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }

    const HEADS: usize = 16;
    const ROW: usize = 72; // 128 IQ4_NL values: four 18-byte blocks

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn report(name: &str, v: &mut [f64]) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        let mean = v.iter().sum::<f64>() / n as f64;
        println!(
            "{name:<10} mean {mean:9.1} us   p50 {:9.1}   p90 {:9.1}   p99 {:9.1}",
            v[n / 2],
            v[n * 9 / 10],
            v[n * 99 / 100]
        );
    }

    pub fn run(path: &str, tokens: usize) {
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        unsafe {
            // GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING
            let file = CreateFileW(wide.as_ptr(), 0x8000_0000, 1, core::ptr::null_mut(), 3, 0, core::ptr::null_mut());
            assert!(file as isize != -1, "cannot open {path}");
            let mut size = 0i64;
            assert!(GetFileSizeEx(file, &mut size) != 0 && size as usize > ROW * HEADS, "file too small");
            // PAGE_READONLY, FILE_MAP_READ
            let map = CreateFileMappingW(file, core::ptr::null_mut(), 2, 0, 0, core::ptr::null());
            assert!(!map.is_null(), "cannot map {path}");
            let base = MapViewOfFile(map, 4, 0, 0, 0);
            assert!(!base.is_null(), "cannot map a view of {path}");

            let rows = size as usize / ROW;
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (std::process::id() as u64) << 20 ^ size as u64);
            let mut pick = || -> [i64; HEADS] {
                let mut a = [0i64; HEADS];
                for x in a.iter_mut() {
                    *x = (rng.next() % rows as u64) as i64;
                }
                a
            };
            let touch = |idx: &[i64; HEADS]| -> u64 {
                let mut s = 0u64;
                for &i in idx {
                    let p = base.add(i as usize * ROW);
                    s += core::ptr::read_volatile(p) as u64 + core::ptr::read_volatile(p.add(ROW - 1)) as u64;
                }
                s
            };
            let us = |t: Instant| t.elapsed().as_secs_f64() * 1e6;

            let (mut serial, mut prefetch, mut resident) = (Vec::new(), Vec::new(), Vec::new());
            let mut sink = 0u64;
            for _ in 0..tokens {
                let idx = pick();
                let t = Instant::now();
                sink += touch(&idx);
                serial.push(us(t));

                let idx = pick();
                let t = Instant::now();
                mk12_ple_prefetch_rows(base, ROW, idx.as_ptr(), HEADS);
                sink += touch(&idx);
                prefetch.push(us(t));

                let t = Instant::now();
                mk12_ple_prefetch_rows(base, ROW, idx.as_ptr(), HEADS);
                resident.push(us(t));
            }
            println!(
                "{:.2} GiB table, {tokens} tokens x {HEADS} rows of {ROW} bytes (checksum bit {})",
                size as f64 / (1u64 << 30) as f64,
                sink & 1
            );
            report("serial", &mut serial);
            report("prefetch", &mut prefetch);
            report("resident", &mut resident);
            UnmapViewOfFile(base);
            CloseHandle(map);
            CloseHandle(file);
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: ple_pagein <PLE shard .gguf> [tokens=300]");
        std::process::exit(2);
    };
    let tokens: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(300).max(10);
    #[cfg(windows)]
    win::run(&path, tokens);
    #[cfg(not(windows))]
    {
        let _ = (path, tokens);
        eprintln!("ple_pagein: the page-in call is Windows-only");
    }
}
