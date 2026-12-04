// src/poly/mk12_cpu_experts_test.cpp - Standalone C++20 unit & integration tests for MK-12Strata cpu_experts.cpp.
//
// Covers:
//   1. Workers(12) parallel execution across 0, 1, 12, 128 tasks (+ negative & nested).
//   2. Aside async start/finish, back-to-back handoffs, and std::runtime_error propagation + recovery.
//   3. cpu_dot_x4(type) for all 6 Qwen4 formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) & cpu_expert_types_ok.
//   4. cpu_experts() end-to-end with F32 weights against exact mathematical ground truth:
//        - Small n <= 48 (zero-alloc stable insertion sort, unsorted pointers, duplicate uses, >kUses)
//        - Odd n_embd / n_ff tail loops (nr == 1) & rows <= kRowsOnCaller
//        - Large n = 64 > 48 (std::stable_sort fallback)
//        - Non-null late mask (two-pass stable partition on order) + wait & meanwhile callbacks
//        - Both gelu=false (SwiGLU + clamp via mk12_swiglu_clamp_f32) and gelu=true.

#include "cpu_experts.hpp"

#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace Q = strata::quant;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                               \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);         \
            ++g_failures;                                                                              \
            return false;                                                                              \
        }                                                                                              \
    } while (0)

#define CHECK_CONT(cond, msg)                                                                          \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);         \
            ++g_failures;                                                                              \
        }                                                                                              \
    } while (0)

struct F32ExpertStorage {
    std::vector<float> gate;  // [n_ff, n_embd]
    std::vector<float> up;    // [n_ff, n_embd]
    std::vector<float> down;  // [n_embd, n_ff]
};

std::vector<F32ExpertStorage> make_f32_experts(int count, int n_embd, int n_ff, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<F32ExpertStorage> pool((size_t) count);
    for (int e = 0; e < count; ++e) {
        pool[(size_t) e].gate.resize((size_t) n_ff * n_embd);
        pool[(size_t) e].up.resize((size_t) n_ff * n_embd);
        pool[(size_t) e].down.resize((size_t) n_embd * n_ff);
        for (float& v : pool[(size_t) e].gate) v = dist(rng);
        for (float& v : pool[(size_t) e].up) v = dist(rng);
        for (float& v : pool[(size_t) e].down) v = dist(rng);
    }
    return pool;
}

std::vector<float> make_inputs(int rows, int n_embd, uint32_t seed, float scale = 2.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> x((size_t) rows * n_embd);
    for (float& v : x) v = dist(rng);
    return x;
}

std::vector<float> ref_cpu_experts_f32(const strata::poly::CpuExpert* experts, int n, int rows, int n_embd, int n_ff,
                                       const float* x, float limit, bool gelu) {
    std::vector<float> out((size_t) rows * n_embd, 0.f);
    std::vector<float> s((size_t) n * n_embd, 0.f);
    std::vector<float> h((size_t) n_ff, 0.f);

    for (int j = 0; j < n; ++j) {
        const auto* gf = reinterpret_cast<const float*>(experts[j].gate);
        const auto* uf = reinterpret_cast<const float*>(experts[j].up);
        const auto* df = reinterpret_cast<const float*>(experts[j].down);
        const float* xr = x + (size_t) experts[j].row * n_embd;

        for (int q = 0; q < n_ff; ++q) {
            double g_acc = 0.0;
            double u_acc = 0.0;
            const float* gr = gf + (size_t) q * n_embd;
            const float* ur = uf + (size_t) q * n_embd;
            for (int c = 0; c < n_embd; ++c) {
                g_acc += (double) gr[c] * xr[c];
                u_acc += (double) ur[c] * xr[c];
            }
            float g = (float) g_acc * experts[j].gate_scale;
            float uv = (float) u_acc * experts[j].up_scale;
            if (gelu) {
                h[(size_t) q] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
            } else {
                g = std::min(g, limit);
                uv = std::clamp(uv, -limit, limit);
                h[(size_t) q] = (g / (1.f + std::exp(-g))) * uv;
            }
        }

        for (int r = 0; r < n_embd; ++r) {
            double d_acc = 0.0;
            const float* dr = df + (size_t) r * n_ff;
            for (int q = 0; q < n_ff; ++q) {
                d_acc += (double) dr[q] * h[(size_t) q];
            }
            s[(size_t) j * n_embd + r] = (float) d_acc;
        }
    }

    for (int r = 0; r < n_embd; ++r) {
        int j = 0;
        for (int row = 0; row < rows; ++row) {
            float acc = 0.f;
            for (; j < n && experts[j].row == row; ++j) {
                acc += experts[j].weight * s[(size_t) j * n_embd + r];
            }
            out[(size_t) row * n_embd + r] = acc;
        }
    }
    return out;
}

bool check_close(const std::vector<float>& got, const std::vector<float>& want, float rel_tol, const char* tag) {
    CHECK(got.size() == want.size(), tag);
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite got[%zu] = %g\n", tag, i, got[i]);
            ++g_failures;
            return false;
        }
        const float tol = rel_tol * std::max(1.0f, std::fabs(want[i]));
        const float diff = std::fabs(got[i] - want[i]);
        if (diff > tol) {
            std::fprintf(stderr, "FAIL [%s]: mismatch at [%zu]: got=%g want=%g diff=%g tol=%g\n", tag, i, got[i],
                         want[i], diff, tol);
            ++g_failures;
            return false;
        }
    }
    return true;
}

// 1. Workers(12) parallel execution across 0, 1, 12, 128 tasks (+ negative & nested).
bool test_workers_12() {
    strata::poly::Workers pool(12);
    CHECK(pool.threads() == 12, "Workers(12) thread count");

    for (const int neg_n : {0, -1, -7}) {
        std::atomic<int> calls{0};
        pool.run(neg_n, [&](int) { calls.fetch_add(1, std::memory_order_relaxed); });
        CHECK(calls.load() == 0, "Workers::run(n<=0) must execute 0 tasks");
    }

    for (const int n : {1, 12, 128}) {
        std::vector<std::atomic<int>> seen((size_t) n);
        for (auto& c : seen) c.store(0, std::memory_order_relaxed);
        std::atomic<int> total{0};
        std::atomic<bool> bad_index{false};

        pool.run(n, [&](int i) {
            if (i < 0 || i >= n) {
                bad_index.store(true, std::memory_order_relaxed);
                return;
            }
            seen[(size_t) i].fetch_add(1, std::memory_order_relaxed);
            total.fetch_add(1, std::memory_order_relaxed);
        });

        CHECK(!bad_index.load(), "Workers::run out-of-range task index");
        CHECK(total.load() == n, "Workers::run total task executions mismatch");
        for (int i = 0; i < n; ++i) {
            CHECK(seen[(size_t) i].load() == 1, "Workers::run task did not execute exactly once");
        }
    }

    // Nested Workers::run inside a worker must serialize safely instead of deadlocking.
    std::atomic<int> outer{0}, inner{0};
    pool.run(12, [&](int) {
        outer.fetch_add(1, std::memory_order_relaxed);
        pool.run(4, [&](int) { inner.fetch_add(1, std::memory_order_relaxed); });
    });
    CHECK(outer.load() == 12, "nested outer task count");
    CHECK(inner.load() == 48, "nested inner task count");

    // A task that throws: the exception comes back on the calling thread once every task has returned, whichever
    // thread ran the task, the tasks not yet started are skipped, and the pool works as before afterwards.
    for (const int thrower : {0, 5, 127}) {
        std::atomic<int> started{0};
        bool caught = false;
        try {
            pool.run(128, [&](int i) {
                started.fetch_add(1, std::memory_order_relaxed);
                if (i == thrower) throw std::runtime_error("task " + std::to_string(i));
            });
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()) == "task " + std::to_string(thrower);
        }
        CHECK(caught, "Workers::run did not rethrow the task's exception on the caller");
        CHECK(started.load() >= 1 && started.load() <= 128, "Workers::run task count after a throw");
        std::atomic<int> after{0};
        pool.run(128, [&](int) { after.fetch_add(1, std::memory_order_relaxed); });
        CHECK(after.load() == 128, "Workers unusable after a task threw");
    }
    {   // every task throws: exactly one exception reaches the caller
        int thrown = 0;
        try {
            pool.run(64, [&](int i) { throw std::logic_error(std::to_string(i)); });
        } catch (const std::logic_error&) {
            ++thrown;
        }
        CHECK(thrown == 1, "Workers::run must deliver one exception when several tasks throw");
    }

    std::printf("PASS: test_workers_12 (0, 1, 12, 128, nested)\n");
    return true;
}

// 2. Aside async start/finish, back-to-back handoffs, and exception propagation + recovery.
bool test_aside() {
    strata::poly::Aside aside;

    // Idle finish() must be a safe no-op.
    aside.finish();

    // Basic start/finish synchronization.
    std::atomic<int> ran{0};
    std::function<void()> fn_basic = [&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        ran.store(1, std::memory_order_release);
    };
    aside.start(fn_basic);
    aside.finish();
    CHECK(ran.load(std::memory_order_acquire) == 1, "Aside basic start/finish did not run");

    // Back-to-back handoffs without intermediate finish(): start() calls finish() internally before launching next.
    constexpr int kHandoffs = 40;
    std::atomic<int> seq{0};
    std::atomic<bool> overlap{false};
    std::atomic<bool> order_err{false};
    std::atomic<bool> in_flight{false};
    std::vector<std::function<void()>> handoffs((size_t) kHandoffs);
    for (int k = 0; k < kHandoffs; ++k) {
        handoffs[(size_t) k] = [&, k] {
            if (in_flight.exchange(true, std::memory_order_acq_rel)) {
                overlap.store(true, std::memory_order_relaxed);
            }
            if (seq.load(std::memory_order_acquire) != k) {
                order_err.store(true, std::memory_order_relaxed);
            }
            seq.store(k + 1, std::memory_order_release);
            in_flight.store(false, std::memory_order_release);
        };
    }
    for (int k = 0; k < kHandoffs; ++k) {
        aside.start(handoffs[(size_t) k]);
    }
    aside.finish();
    CHECK(!overlap.load(), "Aside back-to-back handoffs overlapped");
    CHECK(!order_err.load(), "Aside back-to-back handoffs executed out of order");
    CHECK(seq.load() == kHandoffs, "Aside back-to-back handoffs lost tasks");

    // Exception propagation via finish() and usability afterward.
    std::function<void()> fn_throw = [] { throw std::runtime_error("mk12_aside_boom"); };
    aside.start(fn_throw);
    bool caught = false;
    try {
        aside.finish();
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "mk12_aside_boom");
    }
    CHECK(caught, "Aside::finish() did not rethrow std::runtime_error");

    // Subsequent finish() must not rethrow the cleared exception.
    aside.finish();

    // Aside remains usable after exception.
    std::atomic<int> recovered{0};
    std::function<void()> fn_recover = [&] { recovered.store(99, std::memory_order_release); };
    aside.start(fn_recover);
    aside.finish();
    CHECK(recovered.load(std::memory_order_acquire) == 99, "Aside unusable after exception + finish()");

    // Exception propagation when caller invokes start() directly without explicit finish().
    std::function<void()> fn_throw2 = [] { throw std::runtime_error("mk12_aside_boom_2"); };
    std::atomic<int> after_throw2{0};
    std::function<void()> fn_after2 = [&] { after_throw2.store(1, std::memory_order_release); };
    aside.start(fn_throw2);
    bool caught2 = false;
    try {
        aside.start(fn_after2);
    } catch (const std::runtime_error& e) {
        caught2 = (std::string(e.what()) == "mk12_aside_boom_2");
    }
    CHECK(caught2, "Aside::start() did not rethrow prior task's exception");
    CHECK(after_throw2.load() == 0, "fn_after2 should not have started when prior start() threw");

    // Still usable afterward.
    aside.start(fn_after2);
    aside.finish();
    CHECK(after_throw2.load() == 1, "Aside unusable after exception rethrown in start()");

    std::printf("PASS: test_aside (sync, %d back-to-back handoffs, exception propagation & recovery)\n", kHandoffs);
    return true;
}

// 3. cpu_dot_x4 for all 6 Qwen4 formats + cpu_expert_types_ok validation.
bool test_cpu_dot_x4_and_types_ok() {
    struct FormatCase {
        Q::Type type;
        int id;
        const char* name;
    };
    const FormatCase qwen4_formats[] = {
        {Q::Type::Q8_0, 8, "Q8_0"},
        {Q::Type::Q4_K, 12, "Q4_K"},
        {Q::Type::Q5_K, 13, "Q5_K"},
        {Q::Type::Q6_K, 14, "Q6_K"},
        {Q::Type::IQ4_NL, 20, "IQ4_NL"},
        {Q::Type::IQ4_XS, 23, "IQ4_XS"},
    };

    for (const auto& fc : qwen4_formats) {
        CHECK((int) fc.type == fc.id, fc.name);
        const strata::poly::CpuDotX4 k = strata::poly::cpu_dot_x4(fc.id);
        if (k.one == nullptr || k.four == nullptr) {
            std::fprintf(stderr, "FAIL: cpu_dot_x4(%s=%d) returned null (one=%p four=%p)\n", fc.name, fc.id,
                         (const void*) k.one, (const void*) k.four);
            ++g_failures;
            return false;
        }
    }

    // Float & invalid types have no x4 kernel.
    for (const int t : {(int) Q::Type::F32, (int) Q::Type::F16, (int) Q::Type::BF16, -1, 9999}) {
        const strata::poly::CpuDotX4 k = strata::poly::cpu_dot_x4(t);
        CHECK(k.one == nullptr && k.four == nullptr, "non-x4/invalid type should return null CpuDotX4");
    }

    // Valid shapes for cpu_expert_types_ok.
    std::string err;
    CHECK(strata::poly::cpu_expert_types_ok(0, 0, 16, 20, err), "F32 aligned valid");
    CHECK(strata::poly::cpu_expert_types_ok(0, 0, 7, 13, err), "F32 odd dims valid");
    CHECK(strata::poly::cpu_expert_types_ok(12, 14, 2048, 512, err), "Q4_K/Q6_K valid");
    CHECK(strata::poly::cpu_expert_types_ok(23, 8, 256, 512, err), "IQ4_XS/Q8_0 valid");
    CHECK(strata::poly::cpu_expert_types_ok(13, 20, 256, 256, err), "Q5_K/IQ4_NL valid");

    // Invalid types.
    err.clear();
    CHECK(!strata::poly::cpu_expert_types_ok(-1, 0, 256, 256, err) && !err.empty(), "invalid gu_type -1");
    err.clear();
    CHECK(!strata::poly::cpu_expert_types_ok(0, 9999, 256, 256, err) && !err.empty(), "invalid d_type 9999");
    err.clear();
    CHECK(!strata::poly::cpu_expert_types_ok((int) Q::Type::Q8_K, 0, 256, 256, err) && !err.empty(),
          "Q8_K has no dot kernel");

    // Invalid unaligned shapes.
    err.clear();
    CHECK(!strata::poly::cpu_expert_types_ok(12, 14, 128, 512, err) && !err.empty(), "Q4_K unaligned n_embd=128");
    err.clear();
    CHECK(!strata::poly::cpu_expert_types_ok(12, 14, 2048, 128, err) && !err.empty(), "Q6_K unaligned n_ff=128");
    err.clear();
    CHECK(!strata::poly::cpu_expert_types_ok(8, 8, 48, 64, err) && !err.empty(), "Q8_0 unaligned n_embd=48");
    err.clear();
    CHECK(!strata::poly::cpu_expert_types_ok(20, 23, 256, 128, err) && !err.empty(), "IQ4_XS unaligned n_ff=128");

    std::printf("PASS: test_cpu_dot_x4_and_types_ok (6 Qwen4 x4 formats + valid/invalid shapes)\n");
    return true;
}

// 4. cpu_experts() end-to-end tests with F32 weights against exact mathematical ground truth.
bool test_cpu_experts_f32() {
    strata::poly::Workers pool(12);

    auto build_expert = [](const F32ExpertStorage& st, float weight, int row) {
        strata::poly::CpuExpert e{};
        e.gate = reinterpret_cast<const uint8_t*>(st.gate.data());
        e.up = reinterpret_cast<const uint8_t*>(st.up.data());
        e.down = reinterpret_cast<const uint8_t*>(st.down.data());
        e.weight = weight;
        e.row = row;
        return e;
    };

    // (a) Small n = 15 <= 48 (zero-alloc stable insertion sort on `by`), unsorted expert pointers & duplicates,
    //     rows = 5 (> kRowsOnCaller = 4), gelu = false (SwiGLU + clamp via mk12_swiglu_clamp_f32).
    {
        constexpr int n_embd = 16;
        constexpr int n_ff = 20;
        constexpr int rows = 5;
        constexpr float limit = 1.75f;  // low enough that large scale=2.0 inputs trigger both gate & up clamps
        auto storage = make_f32_experts(6, n_embd, n_ff, 0x1111u, 1.2f);
        auto x = make_inputs(rows, n_embd, 0x2222u, 2.5f);

        const int assign[rows][3] = {
            {5, 2, 4},
            {1, 5, 0},
            {4, 2, 3},
            {0, 3, 5},
            {2, 1, 4},
        };
        const float weights[rows][3] = {
            {0.60f, 0.25f, 0.15f},
            {0.50f, 0.30f, 0.20f},
            {0.40f, 0.40f, 0.20f},
            {0.70f, 0.20f, 0.10f},
            {0.35f, 0.45f, 0.20f},
        };

        std::vector<strata::poly::CpuExpert> experts;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < 3; ++k) {
                experts.push_back(build_expert(storage[(size_t) assign[r][k]], weights[r][k], r));
            }
        }
        const int n = (int) experts.size();  // 15 <= 48
        std::vector<float> out((size_t) rows * n_embd, -123.f);

        strata::poly::cpu_experts(pool, experts.data(), n, rows, 0, 0, 0, n_embd, n_ff, x.data(), limit, false,
                                  out.data());
        const auto want = ref_cpu_experts_f32(experts.data(), n, rows, n_embd, n_ff, x.data(), limit, false);
        if (!check_close(out, want, 1e-5f, "small_n15_swiglu_clamp")) return false;
    }

    // (a2) Small n = 10 <= 48 all pointing to the SAME expert (> kUses = 8 uses in one run, all-equal tie keys).
    {
        constexpr int n_embd = 12;
        constexpr int n_ff = 16;
        constexpr int rows = 10;
        constexpr float limit = 3.0f;
        auto storage = make_f32_experts(1, n_embd, n_ff, 0x3333u, 0.8f);
        auto x = make_inputs(rows, n_embd, 0x4444u, 2.0f);

        std::vector<strata::poly::CpuExpert> experts;
        for (int r = 0; r < rows; ++r) {
            experts.push_back(build_expert(storage[0], 0.25f + 0.05f * (float) r, r));
        }
        std::vector<float> out((size_t) rows * n_embd, 0.f);
        strata::poly::cpu_experts(pool, experts.data(), rows, rows, 0, 0, 0, n_embd, n_ff, x.data(), limit, false,
                                  out.data());
        const auto want = ref_cpu_experts_f32(experts.data(), rows, rows, n_embd, n_ff, x.data(), limit, false);
        if (!check_close(out, want, 1e-5f, "small_n10_same_expert_gt_kUses")) return false;
    }

    // (a3) Deterministic clamp verification: gate*x > limit and |up*x| > limit, plus exact boundary n = 48 & n = 49.
    {
        constexpr int n_embd = 4;
        constexpr int n_ff = 4;
        constexpr float limit = 2.0f;
        F32ExpertStorage st{};
        st.gate.assign((size_t) n_ff * n_embd, 0.f);
        st.up.assign((size_t) n_ff * n_embd, 0.f);
        st.down.assign((size_t) n_embd * n_ff, 0.f);
        // x = {1, 1, 1, 1} -> dot equals sum of row
        // q=0: g=10 (clamped to 2), u=-5 (clamped to -2)
        // q=1: g=10 (clamped to 2), u=+5 (clamped to +2)
        // q=2: g=-3 (not clamped), u=+1 (not clamped)
        // q=3: g=+1 (not clamped), u=-4 (clamped to -2)
        st.gate[0 * n_embd + 0] = 10.f;
        st.up[0 * n_embd + 0] = -5.f;
        st.gate[1 * n_embd + 0] = 10.f;
        st.up[1 * n_embd + 0] = 5.f;
        st.gate[2 * n_embd + 0] = -3.f;
        st.up[2 * n_embd + 0] = 1.f;
        st.gate[3 * n_embd + 0] = 1.f;
        st.up[3 * n_embd + 0] = -4.f;
        for (int r = 0; r < n_embd; ++r) {
            for (int q = 0; q < n_ff; ++q) st.down[(size_t) r * n_ff + q] = (float) (r + 1) * 0.5f;
        }
        const std::vector<float> x_unit(n_embd, 1.0f);
        const strata::poly::CpuExpert e = build_expert(st, 0.75f, 0);
        std::vector<float> out(n_embd, 0.f);
        strata::poly::cpu_experts(pool, &e, 1, 1, 0, 0, 0, n_embd, n_ff, x_unit.data(), limit, false, out.data());
        const auto want = ref_cpu_experts_f32(&e, 1, 1, n_embd, n_ff, x_unit.data(), limit, false);
        if (!check_close(out, want, 1e-5f, "deterministic_swiglu_clamp")) return false;
    }

    for (const int boundary_n : {48, 49}) {
        constexpr int n_embd = 8;
        constexpr int n_ff = 12;
        constexpr float limit = 2.5f;
        auto storage = make_f32_experts(5, n_embd, n_ff, 0x3456u + (uint32_t) boundary_n, 0.9f);
        auto x = make_inputs(boundary_n, n_embd, 0x4567u + (uint32_t) boundary_n, 1.5f);
        std::vector<strata::poly::CpuExpert> experts;
        experts.reserve((size_t) boundary_n);
        for (int r = 0; r < boundary_n; ++r) {
            const int eid = (boundary_n - r) % 5;  // reverse cyclic order -> unsorted gate pointers
            experts.push_back(build_expert(storage[(size_t) eid], 0.1f + 0.01f * (float) (r % 7), r));
        }
        std::vector<float> out((size_t) boundary_n * n_embd, 0.f);
        strata::poly::cpu_experts(pool, experts.data(), boundary_n, boundary_n, 0, 0, 0, n_embd, n_ff, x.data(), limit,
                                  false, out.data());
        const auto want = ref_cpu_experts_f32(experts.data(), boundary_n, boundary_n, n_embd, n_ff, x.data(), limit,
                                              false);
        if (!check_close(out, want, 1e-5f, boundary_n == 48 ? "boundary_n48" : "boundary_n49")) return false;
    }

    // (b) Odd dimensions (n_embd = 7, n_ff = 13 -> nr == 1 tails), rows = 2 (<= kRowsOnCaller), gelu = true.
    {
        constexpr int n_embd = 7;
        constexpr int n_ff = 13;
        constexpr int rows = 2;
        auto storage = make_f32_experts(4, n_embd, n_ff, 0x5555u, 0.9f);
        auto x = make_inputs(rows, n_embd, 0x6666u, 1.8f);

        std::vector<strata::poly::CpuExpert> experts = {
            build_expert(storage[3], 0.55f, 0),
            build_expert(storage[1], 0.30f, 0),
            build_expert(storage[0], 0.15f, 0),
            build_expert(storage[2], 0.45f, 1),
            build_expert(storage[3], 0.35f, 1),
            build_expert(storage[1], 0.20f, 1),
        };
        const int n = (int) experts.size();
        std::vector<float> out((size_t) rows * n_embd, 0.f);

        strata::poly::cpu_experts(pool, experts.data(), n, rows, 0, 0, 0, n_embd, n_ff, x.data(), 7.0f, true,
                                  out.data());
        const auto want = ref_cpu_experts_f32(experts.data(), n, rows, n_embd, n_ff, x.data(), 7.0f, true);
        if (!check_close(out, want, 1e-5f, "odd_dims_gelu_true")) return false;
    }

    // (c) Large n = 64 > 48 (tests std::stable_sort fallback branch), both gelu=false and gelu=true.
    {
        constexpr int n_embd = 16;
        constexpr int n_ff = 24;
        constexpr int rows = 8;
        constexpr int experts_per_row = 8;  // 8 * 8 = 64 > 48
        constexpr float limit = 2.0f;
        auto storage = make_f32_experts(10, n_embd, n_ff, 0x7777u, 1.1f);
        auto x = make_inputs(rows, n_embd, 0x8888u, 2.2f);

        std::mt19937 rng(0x9999u);
        std::vector<strata::poly::CpuExpert> experts;
        experts.reserve(rows * experts_per_row);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < experts_per_row; ++k) {
                const int eid = (int) ((rng() + (uint32_t) (9 - k)) % 10u);
                const float w = 0.05f + 0.02f * (float) ((k + r) % 7);
                experts.push_back(build_expert(storage[(size_t) eid], w, r));
            }
        }
        const int n = (int) experts.size();
        CHECK(n == 64, "large n must be 64");

        for (const bool gelu : {false, true}) {
            std::vector<float> out((size_t) rows * n_embd, 0.f);
            strata::poly::cpu_experts(pool, experts.data(), n, rows, 0, 0, 0, n_embd, n_ff, x.data(), limit, gelu,
                                      out.data());
            const auto want = ref_cpu_experts_f32(experts.data(), n, rows, n_embd, n_ff, x.data(), limit, gelu);
            if (!check_close(out, want, 1e-5f, gelu ? "large_n64_gelu_true" : "large_n64_swiglu")) return false;
        }
    }

    // (d) Non-null late mask (zero-alloc two-pass stable partition on order) + wait + meanwhile callbacks.
    {
        constexpr int n_embd = 16;
        constexpr int n_ff = 32;
        constexpr int rows = 6;
        constexpr float limit = 2.5f;
        auto storage = make_f32_experts(6, n_embd, n_ff, 0xaaaau, 1.0f);
        auto x = make_inputs(rows, n_embd, 0xbbbbu, 2.0f);

        // Experts 1 and 4 are marked late; others are eager.
        const int assign[rows][3] = {
            {4, 0, 2},
            {1, 5, 3},
            {2, 4, 0},
            {5, 1, 3},
            {0, 2, 1},
            {3, 4, 5},
        };
        std::vector<strata::poly::CpuExpert> experts;
        std::vector<uint8_t> late;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < 3; ++k) {
                const int eid = assign[r][k];
                experts.push_back(build_expert(storage[(size_t) eid], 0.2f + 0.1f * (float) k, r));
                late.push_back((eid == 1 || eid == 4) ? 1 : 0);
            }
        }
        const int n = (int) experts.size();  // 18

        for (const bool gelu : {false, true}) {
            std::atomic<int> meanwhile_calls{0};
            std::vector<std::atomic<int>> wait_calls((size_t) n);
            for (auto& c : wait_calls) c.store(0, std::memory_order_relaxed);
            std::atomic<bool> waited_on_non_late{false};

            std::function<void()> meanwhile_fn = [&] {
                meanwhile_calls.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            };
            std::function<void(int)> wait_fn = [&](int j) {
                if (j < 0 || j >= n || late[(size_t) j] == 0) {
                    waited_on_non_late.store(true, std::memory_order_relaxed);
                    return;
                }
                wait_calls[(size_t) j].fetch_add(1, std::memory_order_relaxed);
            };

            std::vector<float> out((size_t) rows * n_embd, 0.f);
            strata::poly::cpu_experts(pool, experts.data(), n, rows, 0, 0, 0, n_embd, n_ff, x.data(), limit, gelu,
                                      out.data(), &meanwhile_fn, late.data(), &wait_fn);

            CHECK(meanwhile_calls.load() == 1, "meanwhile callback must run exactly once");
            CHECK(!waited_on_non_late.load(), "wait callback invoked for non-late expert");

            // At least one wait call must have occurred for each late expert run (eid 1 and eid 4).
            int late_wait_total_e1 = 0, late_wait_total_e4 = 0;
            for (int j = 0; j < n; ++j) {
                if (experts[(size_t) j].gate == reinterpret_cast<const uint8_t*>(storage[1].gate.data())) {
                    late_wait_total_e1 += wait_calls[(size_t) j].load();
                } else if (experts[(size_t) j].gate == reinterpret_cast<const uint8_t*>(storage[4].gate.data())) {
                    late_wait_total_e4 += wait_calls[(size_t) j].load();
                } else {
                    CHECK(wait_calls[(size_t) j].load() == 0, "unexpected wait call on eager expert");
                }
            }
            CHECK(late_wait_total_e1 > 0, "wait callback not invoked for late expert 1");
            CHECK(late_wait_total_e4 > 0, "wait callback not invoked for late expert 4");

            const auto want = ref_cpu_experts_f32(experts.data(), n, rows, n_embd, n_ff, x.data(), limit, gelu);
            if (!check_close(out, want, 1e-5f, gelu ? "late_mask_gelu_true" : "late_mask_swiglu")) return false;
        }

        // All-zero late mask: wait must never be called, meanwhile still called once.
        std::vector<uint8_t> no_late((size_t) n, 0);
        std::atomic<int> meanwhile_calls{0};
        std::atomic<int> any_wait{0};
        std::function<void()> meanwhile_fn = [&] { meanwhile_calls.fetch_add(1, std::memory_order_relaxed); };
        std::function<void(int)> wait_fn = [&](int) { any_wait.fetch_add(1, std::memory_order_relaxed); };
        std::vector<float> out((size_t) rows * n_embd, 0.f);
        strata::poly::cpu_experts(pool, experts.data(), n, rows, 0, 0, 0, n_embd, n_ff, x.data(), limit, false,
                                  out.data(), &meanwhile_fn, no_late.data(), &wait_fn);
        CHECK(meanwhile_calls.load() == 1, "meanwhile with all-zero late mask");
        CHECK(any_wait.load() == 0, "wait called when all late flags are 0");
        const auto want = ref_cpu_experts_f32(experts.data(), n, rows, n_embd, n_ff, x.data(), limit, false);
        if (!check_close(out, want, 1e-5f, "late_mask_all_zero")) return false;
    }

    // (e) Boundary: n = 0 experts zeroes output.
    {
        constexpr int n_embd = 8;
        constexpr int n_ff = 16;
        constexpr int rows = 2;
        auto x = make_inputs(rows, n_embd, 0xccccu, 1.0f);
        std::vector<float> out((size_t) rows * n_embd, -999.f);
        strata::poly::cpu_experts(pool, nullptr, 0, rows, 0, 0, 0, n_embd, n_ff, x.data(), 7.0f, false, out.data());
        for (float v : out) CHECK(v == 0.f, "n=0 should zero output");
    }

    std::printf("PASS: test_cpu_experts_f32 (n<=48, n=64, odd dims, late+wait+meanwhile, gelu=false/true, n=0)\n");
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_workers_12();
    ok &= test_aside();
    ok &= test_cpu_dot_x4_and_types_ok();
    ok &= test_cpu_experts_f32();
    if (!ok || g_failures != 0) {
        std::fprintf(stderr, "mk12_cpu_experts_test: FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("mk12_cpu_experts_test: ALL TESTS PASSED\n");
    return 0;
}
