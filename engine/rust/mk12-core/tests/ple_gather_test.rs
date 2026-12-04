use core::ffi::c_void;
use mk12_core::{
    mk12_dequant_iq4_nl_avx2, mk12_dequant_q8_0_avx2, mk12_ple_gather_dequant, mk12_ple_hash_token,
    mk12_ple_prefetch_rows,
};

const QK4_NL: usize = 32;
const QK8_0: usize = 32;
const PLE_TYPE_Q8_0: u32 = 8;
const PLE_TYPE_IQ4_NL: u32 = 20;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockIQ4NL {
    d: u16,
    qs: [u8; QK4_NL / 2],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct BlockQ8_0 {
    d: u16,
    qs: [i8; QK8_0],
}

const _: () = {
    assert!(core::mem::size_of::<BlockIQ4NL>() == 18);
    assert!(core::mem::size_of::<BlockQ8_0>() == 34);
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn u8(&mut self) -> u8 {
        (self.next() >> 32) as u8
    }

    fn i8(&mut self) -> i8 {
        self.u8() as i8
    }

    /// Generates a mix of positive, negative, zero (+0.0 / -0.0), subnormal, and normal FP16 scales.
    fn f16_scale_varied(&mut self, idx: usize) -> u16 {
        match idx % 10 {
            0 => 0x0000, // +0.0
            1 => 0x8000, // -0.0
            2 => 0x3C00, // +1.0
            3 => 0xBC00, // -1.0
            4 => 0x0001, // smallest positive subnormal
            5 => 0x83FF, // largest negative subnormal
            _ => {
                let sign = ((self.next() & 1) as u16) << 15;
                let exp = (1u16 + (self.next() % 24) as u16) << 10;
                let mant = (self.next() & 0x03FF) as u16;
                sign | exp | mant
            }
        }
    }
}

/// Pure-Rust IEEE-754 binary16 -> binary32 matching x86 F16C `vcvtph2ps`.
fn f16_to_f32_ref(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let norm_mant = ((mant << shift) & 0x03FF) << 13;
            let norm_exp = (127 - 14 - shift) << 23;
            sign | norm_exp | norm_mant
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };

    f32::from_bits(bits)
}

fn ref_dequant_iq4_nl(blocks: &[BlockIQ4NL], k: usize) -> Vec<f32> {
    let nb = k / QK4_NL;
    let mut out = Vec::with_capacity(nb * QK4_NL);
    for b in &blocks[..nb] {
        let d = f16_to_f32_ref(b.d);
        let mut block_out = [0.0f32; QK4_NL];
        for j in 0..16 {
            let lo = (b.qs[j] & 0x0F) as usize;
            let hi = (b.qs[j] >> 4) as usize;
            block_out[j] = d * (KVALUES_IQ4NL[lo] as f32);
            block_out[j + 16] = d * (KVALUES_IQ4NL[hi] as f32);
        }
        out.extend_from_slice(&block_out);
    }
    out
}

fn ref_dequant_q8_0(blocks: &[BlockQ8_0], k: usize) -> Vec<f32> {
    let nb = k / QK8_0;
    let mut out = Vec::with_capacity(nb * QK8_0);
    for b in &blocks[..nb] {
        let d = f16_to_f32_ref(b.d);
        for j in 0..QK8_0 {
            out.push(d * (b.qs[j] as f32));
        }
    }
    out
}

fn assert_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{ctx}[{i}]: bit mismatch got={g} (0x{:08X}) vs want={w} (0x{:08X})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn ref_ple_hash_token(
    ctx: &[i64],
    ngram: usize,
    per_gram: usize,
    mult: &[u64],
    vocab_sizes: &[u64],
    offsets: &[u64],
) -> Vec<i64> {
    let m0 = mult[0];
    let c0 = ctx[0] as u64;
    let base_mix = c0.wrapping_mul(m0);

    let out_len = if ngram >= 2 {
        (ngram - 1) * per_gram
    } else {
        0
    };
    let mut out = vec![0i64; out_len];

    for ng in 2..=ngram {
        let mut mixed = base_mix;
        for j in 1..ng {
            mixed ^= (ctx[j] as u64).wrapping_mul(mult[j]);
        }
        let base = (ng - 2) * per_gram;
        for g in 0..per_gram {
            let h = base + g;
            out[h] = (mixed % vocab_sizes[h] + offsets[h]) as i64;
        }
    }
    out
}

// ============================================================================
// 1. mk12_dequant_iq4_nl_avx2 tests
// ============================================================================

#[test]
fn test_dequant_iq4_nl_all_nibbles_and_scale_signs() {
    // Test every nibble 0..15 in both low and high nibbles (all 256 byte patterns)
    // across negative, zero (+0.0, -0.0), subnormal, extreme finite, and positive FP16 scales.
    let scales: [u16; 9] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // +subnormal min
        0x83FF, // -subnormal max
        0x0400, // +normal min (2^-14)
        0x3C00, // +1.0
        0xBC00, // -1.0
        0x7BFF, // +65504.0
        0xFBFF, // -65504.0
    ];

    for &scale in &scales {
        // 256 byte values = 16 blocks * 16 bytes/block => k = 512
        let mut blocks = Vec::with_capacity(16);
        for blk in 0..16 {
            let mut qs = [0u8; 16];
            for j in 0..16 {
                qs[j] = (blk * 16 + j) as u8;
            }
            blocks.push(BlockIQ4NL { d: scale, qs });
        }

        let k = 16 * QK4_NL;
        let mut got = vec![f32::from_bits(0xDEAD_BEEF); k + 8];
        unsafe {
            mk12_dequant_iq4_nl_avx2(blocks.as_ptr() as *const c_void, got.as_mut_ptr(), k);
        }

        let want = ref_dequant_iq4_nl(&blocks, k);
        assert_bits_eq(&got[..k], &want, &format!("iq4_nl scale=0x{scale:04X}"));
        for &sentinel in &got[k..] {
            assert_eq!(sentinel.to_bits(), 0xDEAD_BEEF, "overwrote past k");
        }
    }

    // Explicit isolated low-nibble sweep (hi = 0) and high-nibble sweep (lo = 0)
    let mut isolated = [BlockIQ4NL {
        d: 0xC200, // -3.0
        qs: [0u8; 16],
    }; 2];
    for j in 0..16 {
        isolated[0].qs[j] = j as u8; // lo = 0..15, hi = 0
        isolated[1].qs[j] = (j as u8) << 4; // lo = 0, hi = 0..15
    }
    let mut got_iso = vec![0.0f32; 64];
    unsafe {
        mk12_dequant_iq4_nl_avx2(isolated.as_ptr() as *const c_void, got_iso.as_mut_ptr(), 64);
    }
    let want_iso = ref_dequant_iq4_nl(&isolated, 64);
    assert_bits_eq(&got_iso, &want_iso, "iq4_nl isolated lo/hi nibbles");
}

#[test]
fn test_dequant_iq4_nl_sizes_32_64_256_1024_and_zero() {
    let mut rng = Rng(0x1122_3344_5566_7788);

    // k = 0 boundary: should not write to dst
    let mut zero_dst = [f32::from_bits(0x7F81_1234); 32];
    unsafe {
        mk12_dequant_iq4_nl_avx2(core::ptr::null(), zero_dst.as_mut_ptr(), 0);
    }
    for v in zero_dst {
        assert_eq!(v.to_bits(), 0x7F81_1234);
    }

    for &k in &[32usize, 64, 256, 1024] {
        let nb = k / QK4_NL;
        let mut blocks = Vec::with_capacity(nb);
        for b in 0..nb {
            let mut qs = [0u8; 16];
            for q in &mut qs {
                *q = rng.u8();
            }
            blocks.push(BlockIQ4NL {
                d: rng.f16_scale_varied(b),
                qs,
            });
        }

        let mut got = vec![f32::from_bits(0xCAFE_BABE); k + 1];
        unsafe {
            mk12_dequant_iq4_nl_avx2(blocks.as_ptr() as *const c_void, got.as_mut_ptr(), k);
        }
        let want = ref_dequant_iq4_nl(&blocks, k);
        assert_bits_eq(&got[..k], &want, &format!("iq4_nl k={k}"));
        assert_eq!(got[k].to_bits(), 0xCAFE_BABE);
    }
}

// ============================================================================
// 2. mk12_dequant_q8_0_avx2 tests
// ============================================================================

#[test]
fn test_dequant_q8_0_full_i8_range_and_scale_signs() {
    let scales: [u16; 9] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // +subnormal min
        0x83FF, // -subnormal max
        0x0400, // +normal min
        0x3E00, // +1.5
        0xBE00, // -1.5
        0x7BFF, // +65504.0
        0xFBFF, // -65504.0
    ];

    for &scale in &scales {
        // 8 blocks * 32 = 256 elements covering full i8 range -128..=127
        let mut blocks = Vec::with_capacity(8);
        for blk in 0..8 {
            let mut qs = [0i8; QK8_0];
            for j in 0..QK8_0 {
                let val = -128i32 + (blk * QK8_0 + j) as i32;
                qs[j] = val as i8;
            }
            blocks.push(BlockQ8_0 { d: scale, qs });
        }

        let k = 8 * QK8_0;
        let mut got = vec![f32::from_bits(0xDEAD_C0DE); k + 4];
        unsafe {
            mk12_dequant_q8_0_avx2(blocks.as_ptr() as *const c_void, got.as_mut_ptr(), k);
        }
        let want = ref_dequant_q8_0(&blocks, k);
        assert_bits_eq(&got[..k], &want, &format!("q8_0 full_i8 scale=0x{scale:04X}"));
        for &sentinel in &got[k..] {
            assert_eq!(sentinel.to_bits(), 0xDEAD_C0DE, "overwrote past k");
        }
    }
}

#[test]
fn test_dequant_q8_0_sizes_32_64_256_1024_and_zero() {
    let mut rng = Rng(0xA5A5_5A5A_0123_4567);

    // k = 0 boundary
    let mut zero_dst = [f32::from_bits(0x1357_9BDF); 16];
    unsafe {
        mk12_dequant_q8_0_avx2(core::ptr::null(), zero_dst.as_mut_ptr(), 0);
    }
    for v in zero_dst {
        assert_eq!(v.to_bits(), 0x1357_9BDF);
    }

    for &k in &[32usize, 64, 256, 1024] {
        let nb = k / QK8_0;
        let mut blocks = Vec::with_capacity(nb);
        for b in 0..nb {
            let mut qs = [0i8; QK8_0];
            for q in &mut qs {
                *q = rng.i8();
            }
            blocks.push(BlockQ8_0 {
                d: rng.f16_scale_varied(b),
                qs,
            });
        }

        let mut got = vec![f32::from_bits(0xBAD0_F00D); k + 1];
        unsafe {
            mk12_dequant_q8_0_avx2(blocks.as_ptr() as *const c_void, got.as_mut_ptr(), k);
        }
        let want = ref_dequant_q8_0(&blocks, k);
        assert_bits_eq(&got[..k], &want, &format!("q8_0 k={k}"));
        assert_eq!(got[k].to_bits(), 0xBAD0_F00D);
    }
}

// ============================================================================
// 3. mk12_ple_hash_token tests
// ============================================================================

#[test]
fn test_ple_hash_token_wrapping_and_range_invariant() {
    let mult: [u64; 3] = [
        0x9E37_79B9_7F4A_7C15, // golden ratio 64-bit
        0xBF58_476D_1CE4_E5B9, // splitmix64 multiplier
        u64::MAX - 1,          // extreme wrapping multiplier
    ];

    let ctx_cases: [[i64; 3]; 6] = [
        [0, 0, 0],
        [-1, -2, -3],
        [i64::MIN, i64::MAX, -1],
        [128_000, 0, 248_319],
        [-999_999_937, 42, i64::MAX],
        [i64::MAX, i64::MIN, 1_000_000_007],
    ];

    for &ngram in &[1usize, 2, 3] {
        for &per_gram in &[1usize, 4, 8] {
            let total_heads = if ngram >= 2 {
                (ngram - 1) * per_gram
            } else {
                0
            };

            let vocab_sizes: Vec<u64> = (0..total_heads.max(1))
                .map(|h| 1 + ((h as u64) * 997 + 17) % 50_003)
                .collect();
            let offsets: Vec<u64> = (0..total_heads.max(1))
                .map(|h| (h as u64) * 100_000 + 7)
                .collect();

            for (case_idx, ctx) in ctx_cases.iter().enumerate() {
                const SENTINEL: i64 = -0x5555_6666_7777_1234;
                let mut dst = vec![SENTINEL; total_heads + 2];

                unsafe {
                    mk12_ple_hash_token(
                        ctx.as_ptr(),
                        ngram,
                        per_gram,
                        mult.as_ptr(),
                        vocab_sizes.as_ptr(),
                        offsets.as_ptr(),
                        dst.as_mut_ptr(),
                    );
                }

                let want = ref_ple_hash_token(
                    ctx,
                    ngram,
                    per_gram,
                    &mult,
                    &vocab_sizes,
                    &offsets,
                );
                assert_eq!(
                    &dst[..total_heads],
                    want.as_slice(),
                    "hash mismatch ngram={ngram} per_gram={per_gram} case={case_idx}"
                );

                // Range invariant: offsets[i] <= dst[i] < offsets[i] + vocab_sizes[i]
                for i in 0..total_heads {
                    let val = dst[i] as u64;
                    assert!(
                        val >= offsets[i] && val < offsets[i] + vocab_sizes[i],
                        "range invariant violated at head {i}: val={val}, off={}, vs={}",
                        offsets[i],
                        vocab_sizes[i]
                    );
                }

                // Ensure no out-of-bounds writes (including ngram == 1 writing 0 entries)
                for &tail in &dst[total_heads..] {
                    assert_eq!(tail, SENTINEL, "wrote past expected head count");
                }
            }
        }
    }
}

#[test]
fn test_ple_hash_token_ngram_isolation_and_per_gram_zero() {
    let mult = [0x9E37_79B9_7F4A_7C15u64, 0x94D0_49BB_1331_11EBu64, 0xD6E8_FEB8_6659_FD93u64];
    let vocab_sizes = [1024u64; 8];
    let offsets = [500u64; 8];

    // per_gram = 0 writes nothing
    let ctx = [11i64, 22, 33];
    let mut dst_zero = [-777i64; 4];
    unsafe {
        mk12_ple_hash_token(
            ctx.as_ptr(),
            3,
            0,
            mult.as_ptr(),
            vocab_sizes.as_ptr(),
            offsets.as_ptr(),
            dst_zero.as_mut_ptr(),
        );
    }
    assert_eq!(dst_zero, [-777i64; 4]);

    // ngram = 2 must not depend on ctx[2]
    let ctx_a = [12345i64, -67890, 111];
    let ctx_b = [12345i64, -67890, 999_999_999];
    let mut dst_a = [0i64; 4];
    let mut dst_b = [0i64; 4];
    unsafe {
        mk12_ple_hash_token(
            ctx_a.as_ptr(),
            2,
            4,
            mult.as_ptr(),
            vocab_sizes.as_ptr(),
            offsets.as_ptr(),
            dst_a.as_mut_ptr(),
        );
        mk12_ple_hash_token(
            ctx_b.as_ptr(),
            2,
            4,
            mult.as_ptr(),
            vocab_sizes.as_ptr(),
            offsets.as_ptr(),
            dst_b.as_mut_ptr(),
        );
    }
    assert_eq!(dst_a, dst_b);
}

// ============================================================================
// 4. mk12_ple_gather_dequant tests
// ============================================================================

#[test]
fn test_ple_gather_dequant_16_heads_iq4_nl_and_q8_0() {
    let mut rng = Rng(0xFEED_FACE_CAFE_1234);
    const TABLE_ROWS: usize = 192;
    const N_HEADS: usize = 16;

    // Test head_dim = 64, 128, 256 to exercise all prefetch thresholds (> 64 and > 128 bytes)
    for &head_dim in &[64usize, 128, 256] {
        let blocks_per_row = head_dim / QK4_NL;

        // --- IQ4_NL (type = 20) ---
        let iq4_tight_bytes = blocks_per_row * core::mem::size_of::<BlockIQ4NL>();
        // Test both tight row stride and padded row stride (+8 bytes)
        for &row_bytes in &[iq4_tight_bytes, iq4_tight_bytes + 8] {
            let mut table = vec![0u8; TABLE_ROWS * row_bytes];
            let mut ref_rows = Vec::with_capacity(TABLE_ROWS * blocks_per_row);
            for r in 0..TABLE_ROWS {
                for b in 0..blocks_per_row {
                    let mut qs = [0u8; 16];
                    for q in &mut qs {
                        *q = rng.u8();
                    }
                    let blk = BlockIQ4NL {
                        d: rng.f16_scale_varied(r * blocks_per_row + b),
                        qs,
                    };
                    ref_rows.push(blk);
                    let off = r * row_bytes + b * core::mem::size_of::<BlockIQ4NL>();
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            &blk as *const BlockIQ4NL as *const u8,
                            table.as_mut_ptr().add(off),
                            core::mem::size_of::<BlockIQ4NL>(),
                        );
                    }
                }
            }

            // Pseudo-random non-monotonic gather indices across the table
            let indices: Vec<i64> = (0..N_HEADS)
                .map(|h| ((h * 73 + 41) % TABLE_ROWS) as i64)
                .collect();
            let mut got = vec![f32::from_bits(0xDEAD_BEEF); N_HEADS * head_dim + 4];
            let ret = unsafe {
                mk12_ple_gather_dequant(
                    PLE_TYPE_IQ4_NL,
                    table.as_ptr(),
                    row_bytes,
                    indices.as_ptr(),
                    N_HEADS,
                    head_dim,
                    got.as_mut_ptr(),
                )
            };
            assert_eq!(ret, 1, "IQ4_NL should return 1");

            for (h, &row_idx) in indices.iter().enumerate() {
                let row_blocks =
                    &ref_rows[(row_idx as usize) * blocks_per_row..(row_idx as usize + 1) * blocks_per_row];
                let want = ref_dequant_iq4_nl(row_blocks, head_dim);
                assert_bits_eq(
                    &got[h * head_dim..(h + 1) * head_dim],
                    &want,
                    &format!("gather IQ4_NL dim={head_dim} stride={row_bytes} head={h}"),
                );
            }
            for &s in &got[N_HEADS * head_dim..] {
                assert_eq!(s.to_bits(), 0xDEAD_BEEF);
            }
        }

        // --- Q8_0 (type = 8) ---
        let q8_tight_bytes = blocks_per_row * core::mem::size_of::<BlockQ8_0>();
        for &row_bytes in &[q8_tight_bytes, q8_tight_bytes + 12] {
            let mut table = vec![0u8; TABLE_ROWS * row_bytes];
            let mut ref_rows = Vec::with_capacity(TABLE_ROWS * blocks_per_row);
            for r in 0..TABLE_ROWS {
                for b in 0..blocks_per_row {
                    let mut qs = [0i8; QK8_0];
                    for q in &mut qs {
                        *q = rng.i8();
                    }
                    let blk = BlockQ8_0 {
                        d: rng.f16_scale_varied(r * blocks_per_row + b),
                        qs,
                    };
                    ref_rows.push(blk);
                    let off = r * row_bytes + b * core::mem::size_of::<BlockQ8_0>();
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            &blk as *const BlockQ8_0 as *const u8,
                            table.as_mut_ptr().add(off),
                            core::mem::size_of::<BlockQ8_0>(),
                        );
                    }
                }
            }

            let indices: Vec<i64> = (0..N_HEADS)
                .map(|h| ((h * 59 + 17) % TABLE_ROWS) as i64)
                .collect();
            let mut got = vec![f32::from_bits(0xBEEF_CAFE); N_HEADS * head_dim + 4];
            let ret = unsafe {
                mk12_ple_gather_dequant(
                    PLE_TYPE_Q8_0,
                    table.as_ptr(),
                    row_bytes,
                    indices.as_ptr(),
                    N_HEADS,
                    head_dim,
                    got.as_mut_ptr(),
                )
            };
            assert_eq!(ret, 1, "Q8_0 should return 1");

            for (h, &row_idx) in indices.iter().enumerate() {
                let row_blocks =
                    &ref_rows[(row_idx as usize) * blocks_per_row..(row_idx as usize + 1) * blocks_per_row];
                let want = ref_dequant_q8_0(row_blocks, head_dim);
                assert_bits_eq(
                    &got[h * head_dim..(h + 1) * head_dim],
                    &want,
                    &format!("gather Q8_0 dim={head_dim} stride={row_bytes} head={h}"),
                );
            }
            for &s in &got[N_HEADS * head_dim..] {
                assert_eq!(s.to_bits(), 0xBEEF_CAFE);
            }
        }
    }
}

#[test]
fn test_ple_gather_dequant_duplicate_indices_and_n_heads_0_1() {
    let mut rng = Rng(0x0987_6543_21FE_DCBA);
    const HEAD_DIM: usize = 64;
    const BLOCKS_PER_ROW: usize = HEAD_DIM / QK4_NL;
    const TABLE_ROWS: usize = 16;

    // IQ4_NL table
    let mut iq4_table = Vec::with_capacity(TABLE_ROWS * BLOCKS_PER_ROW);
    for r in 0..TABLE_ROWS * BLOCKS_PER_ROW {
        let mut qs = [0u8; 16];
        for q in &mut qs {
            *q = rng.u8();
        }
        iq4_table.push(BlockIQ4NL {
            d: rng.f16_scale_varied(r),
            qs,
        });
    }
    let iq4_row_bytes = BLOCKS_PER_ROW * core::mem::size_of::<BlockIQ4NL>();

    // Q8_0 table
    let mut q8_table = Vec::with_capacity(TABLE_ROWS * BLOCKS_PER_ROW);
    for r in 0..TABLE_ROWS * BLOCKS_PER_ROW {
        let mut qs = [0i8; QK8_0];
        for q in &mut qs {
            *q = rng.i8();
        }
        q8_table.push(BlockQ8_0 {
            d: rng.f16_scale_varied(r),
            qs,
        });
    }
    let q8_row_bytes = BLOCKS_PER_ROW * core::mem::size_of::<BlockQ8_0>();

    // 1. Duplicate indices across 16 heads (same row repeated & colliding pairs)
    let dup_indices: [i64; 16] = [5, 5, 5, 5, 0, 15, 0, 15, 7, 7, 11, 11, 5, 0, 15, 7];
    let mut got_iq4 = vec![0.0f32; 16 * HEAD_DIM];
    let ret_iq4 = unsafe {
        mk12_ple_gather_dequant(
            PLE_TYPE_IQ4_NL,
            iq4_table.as_ptr() as *const u8,
            iq4_row_bytes,
            dup_indices.as_ptr(),
            16,
            HEAD_DIM,
            got_iq4.as_mut_ptr(),
        )
    };
    assert_eq!(ret_iq4, 1);
    for (h, &idx) in dup_indices.iter().enumerate() {
        let want = ref_dequant_iq4_nl(
            &iq4_table[(idx as usize) * BLOCKS_PER_ROW..(idx as usize + 1) * BLOCKS_PER_ROW],
            HEAD_DIM,
        );
        assert_bits_eq(
            &got_iq4[h * HEAD_DIM..(h + 1) * HEAD_DIM],
            &want,
            &format!("dup IQ4_NL head={h}"),
        );
    }

    let mut got_q8 = vec![0.0f32; 16 * HEAD_DIM];
    let ret_q8 = unsafe {
        mk12_ple_gather_dequant(
            PLE_TYPE_Q8_0,
            q8_table.as_ptr() as *const u8,
            q8_row_bytes,
            dup_indices.as_ptr(),
            16,
            HEAD_DIM,
            got_q8.as_mut_ptr(),
        )
    };
    assert_eq!(ret_q8, 1);
    for (h, &idx) in dup_indices.iter().enumerate() {
        let want = ref_dequant_q8_0(
            &q8_table[(idx as usize) * BLOCKS_PER_ROW..(idx as usize + 1) * BLOCKS_PER_ROW],
            HEAD_DIM,
        );
        assert_bits_eq(
            &got_q8[h * HEAD_DIM..(h + 1) * HEAD_DIM],
            &want,
            &format!("dup Q8_0 head={h}"),
        );
    }

    // 2. n_heads = 0: returns 1 without reading indices/table or writing dst
    let mut zero_dst = [f32::from_bits(0xFACE_B00C); HEAD_DIM];
    for &(ty, rb) in &[(PLE_TYPE_IQ4_NL, iq4_row_bytes), (PLE_TYPE_Q8_0, q8_row_bytes)] {
        let ret = unsafe {
            mk12_ple_gather_dequant(
                ty,
                core::ptr::null(),
                rb,
                core::ptr::null(),
                0,
                HEAD_DIM,
                zero_dst.as_mut_ptr(),
            )
        };
        assert_eq!(ret, 1, "n_heads=0 should still return 1 for type={ty}");
        for v in zero_dst {
            assert_eq!(v.to_bits(), 0xFACE_B00C);
        }
    }

    // 3. n_heads = 1
    let one_idx = [13i64];
    let mut one_iq4 = vec![f32::from_bits(0x1111_2222); HEAD_DIM + 2];
    assert_eq!(
        unsafe {
            mk12_ple_gather_dequant(
                PLE_TYPE_IQ4_NL,
                iq4_table.as_ptr() as *const u8,
                iq4_row_bytes,
                one_idx.as_ptr(),
                1,
                HEAD_DIM,
                one_iq4.as_mut_ptr(),
            )
        },
        1
    );
    assert_bits_eq(
        &one_iq4[..HEAD_DIM],
        &ref_dequant_iq4_nl(&iq4_table[13 * BLOCKS_PER_ROW..14 * BLOCKS_PER_ROW], HEAD_DIM),
        "n_heads=1 IQ4_NL",
    );
    assert_eq!(one_iq4[HEAD_DIM].to_bits(), 0x1111_2222);
    assert_eq!(one_iq4[HEAD_DIM + 1].to_bits(), 0x1111_2222);

    let mut one_q8 = vec![f32::from_bits(0x3333_4444); HEAD_DIM + 2];
    assert_eq!(
        unsafe {
            mk12_ple_gather_dequant(
                PLE_TYPE_Q8_0,
                q8_table.as_ptr() as *const u8,
                q8_row_bytes,
                one_idx.as_ptr(),
                1,
                HEAD_DIM,
                one_q8.as_mut_ptr(),
            )
        },
        1
    );
    assert_bits_eq(
        &one_q8[..HEAD_DIM],
        &ref_dequant_q8_0(&q8_table[13 * BLOCKS_PER_ROW..14 * BLOCKS_PER_ROW], HEAD_DIM),
        "n_heads=1 Q8_0",
    );
    assert_eq!(one_q8[HEAD_DIM].to_bits(), 0x3333_4444);
    assert_eq!(one_q8[HEAD_DIM + 1].to_bits(), 0x3333_4444);
}

#[test]
fn test_ple_gather_dequant_unsupported_types_return_zero_untouched() {
    let unsupported = [0u32, 1, 2, 7, 9, 12, 19, 21, 99, u32::MAX];
    const SENTINEL: u32 = 0xDEAD_BEEF;

    for &ple_type in &unsupported {
        let mut dst = vec![f32::from_bits(SENTINEL); 16 * 64];
        let ret = unsafe {
            mk12_ple_gather_dequant(
                ple_type,
                core::ptr::null(),
                64,
                core::ptr::null(),
                16,
                64,
                dst.as_mut_ptr(),
            )
        };
        assert_eq!(
            ret, 0,
            "unsupported ple_type={ple_type} must return 0 for fallback"
        );
        for (i, v) in dst.iter().enumerate() {
            assert_eq!(
                v.to_bits(),
                SENTINEL,
                "unsupported ple_type={ple_type} corrupted dst[{i}]"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// mk12_ple_prefetch_rows: advisory page-in of the step's rows (one OS call per 256 rows)
// ---------------------------------------------------------------------------

#[test]
fn ple_prefetch_rows_rejects_empty_and_null_inputs() {
    let table = vec![0u8; 72 * 8];
    let idx = [0i64, 1, 2];
    unsafe {
        assert_eq!(mk12_ple_prefetch_rows(core::ptr::null(), 72, idx.as_ptr(), 3), 0);
        assert_eq!(mk12_ple_prefetch_rows(table.as_ptr(), 72, core::ptr::null(), 3), 0);
        assert_eq!(mk12_ple_prefetch_rows(table.as_ptr(), 0, idx.as_ptr(), 3), 0);
        assert_eq!(mk12_ple_prefetch_rows(table.as_ptr(), 72, idx.as_ptr(), 0), 0);
    }
}

#[test]
fn ple_prefetch_rows_hands_over_every_valid_row_across_chunks() {
    const ROW: usize = 72;
    const ROWS: usize = 4096;
    let table = vec![0x5Au8; ROW * ROWS];
    let before = table.clone();
    // 16 heads (one decode token), exactly one chunk, one over, and several chunks (a 64-token step)
    for n in [1usize, 16, 255, 256, 257, 1024, 1500] {
        let idx: Vec<i64> = (0..n).map(|i| ((i * 2_654_435_761usize) % ROWS) as i64).collect();
        let handed = unsafe { mk12_ple_prefetch_rows(table.as_ptr(), ROW, idx.as_ptr(), n) };
        if cfg!(windows) {
            assert_eq!(handed, n, "n = {n}");
        } else {
            assert_eq!(handed, 0, "no page-in call on this platform");
        }
    }
    assert_eq!(table, before, "advisory only: the table is never written");
}

#[test]
fn ple_prefetch_rows_skips_negative_indices() {
    const ROW: usize = 72;
    let table = vec![0u8; ROW * 64];
    let idx = [3i64, -1, 7, i64::MIN, 9];
    let handed = unsafe { mk12_ple_prefetch_rows(table.as_ptr(), ROW, idx.as_ptr(), idx.len()) };
    assert_eq!(handed, if cfg!(windows) { 3 } else { 0 });
}

#[test]
fn ple_prefetch_then_gather_matches_gather_alone() {
    const HEAD_DIM: usize = 128;
    const N_HEADS: usize = 16;
    const ROWS: usize = 512;
    let row_bytes = (HEAD_DIM / QK4_NL) * core::mem::size_of::<BlockIQ4NL>();
    let mut rng = Rng(0xC0FF_EE11_2233_4455);
    let mut table = vec![0u8; ROWS * row_bytes];
    for b in table.iter_mut() {
        *b = rng.u8();
    }
    // keep every block's FP16 scale finite so the comparison is on ordinary values
    for blk in 0..(ROWS * HEAD_DIM / QK4_NL) {
        let at = blk * core::mem::size_of::<BlockIQ4NL>();
        table[at] = 0x00;
        table[at + 1] = 0x3C; // +1.0
    }
    let idx: Vec<i64> = (0..N_HEADS).map(|h| ((h * 37 + 11) % ROWS) as i64).collect();
    let mut plain = vec![0f32; N_HEADS * HEAD_DIM];
    let mut warmed = vec![0f32; N_HEADS * HEAD_DIM];
    unsafe {
        assert_eq!(
            mk12_ple_gather_dequant(PLE_TYPE_IQ4_NL, table.as_ptr(), row_bytes, idx.as_ptr(), N_HEADS, HEAD_DIM, plain.as_mut_ptr()),
            1
        );
        mk12_ple_prefetch_rows(table.as_ptr(), row_bytes, idx.as_ptr(), N_HEADS);
        assert_eq!(
            mk12_ple_gather_dequant(PLE_TYPE_IQ4_NL, table.as_ptr(), row_bytes, idx.as_ptr(), N_HEADS, HEAD_DIM, warmed.as_mut_ptr()),
            1
        );
    }
    for (a, b) in plain.iter().zip(warmed.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
