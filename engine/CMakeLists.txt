# MK-12Strata Engine - Qwen4-35B-A3B Exclusive Build
#
# Tuned on:
#   - GPU: NVIDIA GeForce RTX 5070 12 GB (Blackwell sm_120).  Builds for RTX 30 (sm_86) and RTX 40 (sm_89) too; the
#     Blackwell FP4 kernels (sm_120a, below) are probed at run time and left out on the older cards.
#   - CPU: AMD Ryzen 9 5900X (Zen 3).  The code needs x86-64-v3 only (AVX2 + FMA3 + F16C + BMI2): Intel Haswell or AMD
#     Zen and newer.
#   - RAM: 32 GB (OS-cached 11.52 GiB PLE shard + Rust/ASM 4-row CPU experts + Q8_0 / BasinKV)
#   - Models: Qwen4-35B-A3B 4-bit (UD-Q4_K_XL and UD-IQ4_XS) exclusively
cmake_minimum_required(VERSION 3.24)

# Set BEFORE enable_language(CUDA) so CMake never falls back to sm_75.  -DCMAKE_CUDA_ARCHITECTURES=120 builds for
# RTX 50 only, about a third of the CUDA compile time.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES "86-real;89-real;120" CACHE STRING "RTX 30 (sm_86), RTX 40 (sm_89), RTX 50 (sm_120)")
endif()

project(mk12strata VERSION 0.1.66 LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# CUDA 13.0 with VS 2019 host compiler (19.29) ignores -std=c++20 and falls back to C++14;
# C++17 is natively supported by both CUDA 13.0 nvcc and MSVC 19.29.
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MSVC)
  add_compile_definitions(_ENABLE_EXTENDED_ALIGNED_STORAGE)
  if(NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:/O2>
      $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>
      $<$<COMPILE_LANGUAGE:CXX>:/Zi>
    )
    add_link_options(/DEBUG /OPT:REF /OPT:ICF /NODEFAULTLIB:LIBCMT)
  endif()
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3;-march=x86-64-v3;-mtune=znver3>)
endif()

add_compile_definitions(
  STRATA_VERSION="${PROJECT_VERSION}-mk12"
  STRATA_VERIFY_MAX_T=8
  STRATA_Q6K_EXPERTS=1
)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
  message(WARNING
    "MK-12Strata targets RTX 5070 Blackwell (sm_120) which requires CUDA Toolkit 13.0+ "
    "(detected CUDA ${CMAKE_CUDA_COMPILER_VERSION}). Install CUDA 13.0+ before compiling.")
endif()

set(_mk12_gpu_blas CUDA::cublas)
if(TARGET CUDA::cublasLt AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
  list(APPEND _mk12_gpu_blas CUDA::cublasLt)
  add_compile_definitions(STRATA_CUBLASLT_MXFP8=1)
endif()

# ---- 1. Rust + Zen 3 AVX2/FMA3/F16C + Inline ASM Core (mk12_core) ----------
find_program(CARGO_EXECUTABLE cargo REQUIRED)
set(MK12_RUST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rust/mk12-core")
if(WIN32)
  set(MK12_RUST_LIB "${MK12_RUST_DIR}/target/release/mk12_core.lib")
else()
  set(MK12_RUST_LIB "${MK12_RUST_DIR}/target/release/libmk12_core.a")
endif()

add_custom_command(
  OUTPUT "${MK12_RUST_LIB}"
  COMMAND "${CARGO_EXECUTABLE}" build --release
  WORKING_DIRECTORY "${MK12_RUST_DIR}"
  DEPENDS
    "${MK12_RUST_DIR}/Cargo.toml"
    "${MK12_RUST_DIR}/Cargo.lock"
    "${MK12_RUST_DIR}/.cargo/config.toml"
    "${MK12_RUST_DIR}/src/lib.rs"
    "${MK12_RUST_DIR}/src/pool.rs"
    "${MK12_RUST_DIR}/src/quant_asm.rs"
    "${MK12_RUST_DIR}/src/ple.rs"
    "${MK12_RUST_DIR}/src/route_simd.rs"
  COMMENT "Building mk12-core (Rust znver3 + AVX2/FMA3/F16C + inline ASM)"
)
add_custom_target(mk12_core_build ALL DEPENDS "${MK12_RUST_LIB}")

add_library(mk12_core STATIC IMPORTED GLOBAL)
set_target_properties(mk12_core PROPERTIES IMPORTED_LOCATION "${MK12_RUST_LIB}")
add_dependencies(mk12_core mk12_core_build)
if(WIN32)
  set_target_properties(mk12_core PROPERTIES
    INTERFACE_LINK_LIBRARIES "ws2_32;bcrypt;userenv;ntdll;advapi32")
endif()

# ---- 2. Header-only interface helpers --------------------------------------
add_library(strata_warnings INTERFACE)
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---- 3. Zen 3 Quant Layer (strata_quant + mk12_core, zero ggml) ------------
add_library(strata_quant STATIC
  src/quant/types.cpp
  src/quant/isa.cpp
  src/quant/dispatch.cpp
  src/quant/selfcheck.cpp
  src/quant/act_ref.cpp
  src/quant/dot_generic.cpp
  src/quant/dequant.cpp
  src/quant/tmac.cpp
  src/quant/x86/dot_avx2.cpp
  src/quant/x86/act_avx2.cpp
  src/quant/x86/tmac_avx2.cpp
)
target_include_directories(strata_quant PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/quant)
target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1)
target_link_libraries(strata_quant PUBLIC mk12_core)
if(MSVC)
  set_source_files_properties(
    src/quant/x86/dot_avx2.cpp src/quant/x86/act_avx2.cpp src/quant/x86/tmac_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties(
    src/quant/x86/dot_avx2.cpp src/quant/x86/act_avx2.cpp src/quant/x86/tmac_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "-march=x86-64-v3;-mtune=znver3;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
endif()

# ---- 4. Minimal GPU Runtime (strata_core) ----------------------------------
add_library(strata_core STATIC
  src/core/device.cu
  src/core/pinned.cu
  src/platform/memory.cpp
  src/platform/io_priority.cpp
  src/core/graph.cpp
  src/core/weights.cpp
  src/core/layout.cpp
)
target_include_directories(strata_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(strata_core PUBLIC STRATA_HAVE_DFLASH2=1)
target_link_libraries(strata_core PUBLIC strata_plan strata_warnings CUDA::cudart ${CMAKE_DL_LIBS})

# ---- 5. Minimal Blackwell CUDA Kernels Used by Qwen4 strata-poly -----------
# Drops 50 unused Flash-Next/HIP/RDNA kernels so CUDA eager module loading keeps
# maximum VRAM free for Qwen4 routed experts on RTX 5070 12 GB.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
  add_library(strata_pf_fp4 STATIC src/kernels/cuda/nvfp4_decode_sm120.cu)
  set_target_properties(strata_pf_fp4 PROPERTIES CUDA_ARCHITECTURES "120a-real")
  target_compile_options(strata_pf_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  if(MSVC)
    target_compile_options(strata_pf_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
  endif()
else()
  add_library(strata_pf_fp4 STATIC src/kernels/cuda/nvfp4_decode_sm120_absent.cpp)
endif()
target_include_directories(strata_pf_fp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_pf_fp4 PUBLIC strata_quant CUDA::cudart)

add_library(strata_kernels STATIC
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/cuda/i8_mma.cu
  src/kernels/cuda/dense_i8_tc.cu
  src/kernels/cuda/mk12_pdl_stubs.cu
)
target_include_directories(strata_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
target_link_libraries(strata_kernels PUBLIC strata_core strata_artifact strata_pf_fp4)
if(MSVC)
  target_compile_options(strata_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

# Tensor-core Gated DeltaNet recurrence (FP32/BF16 hi+lo math, no fast-math)
add_library(strata_gdn_mma STATIC src/kernels/cuda/gdn_mma.cu)
target_include_directories(strata_gdn_mma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_gdn_mma PRIVATE CUDA::cudart)

# Speculative decoding controller & policy
add_library(strata_spec STATIC
  src/spec/controller.cpp
  src/spec/draft_policy.cpp
  src/spec/draft_source.cpp
  src/spec/suffix_drafter.cpp
)
target_include_directories(strata_spec PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Prompt MMQ + FlashAttention + Blackwell sm_120a block-scaled FP4 MMA
add_library(strata_poly_nvfp4_x2 OBJECT src/poly/mmq_nvfp4_x2.cu)
set_target_properties(strata_poly_nvfp4_x2 PROPERTIES CUDA_ARCHITECTURES "120a-real")
target_include_directories(strata_poly_nvfp4_x2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

add_library(strata_poly_mmq STATIC
  src/poly/mmq_own.cu
  src/poly/fattn.cu
  $<TARGET_OBJECTS:strata_poly_nvfp4_x2>
)
target_include_directories(strata_poly_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_OWN=1 STRATA_POLY_X2=1 PUBLIC STRATA_POLY_GDN_MMA=1)
set_source_files_properties(src/poly/fattn.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)
target_link_libraries(strata_poly_mmq PUBLIC strata_kernels strata_gdn_mma CUDA::cudart)

# ---- 6. MK-12Strata Qwen4-35B-A3B Engine Executable (strata-poly) ----------
add_executable(strata-poly
  src/poly/main.cpp
  src/poly/engine.cpp
  src/poly/qwen4.cpp
  src/poly/qwen4.cu
  src/poly/basinkv.cpp
  src/poly/basinkv.cu
  src/poly/dflash2_poly.cu
  src/poly/expert_card.cpp
  src/poly/cpu_experts.cpp
  src/poly/kernels.cu
  src/poly/spill.cpp
  src/core/conversation_memory.cpp
  src/core/conversation_file.cpp
)
if(MSVC)
  target_sources(strata-poly PRIVATE cmake/strata-utf8.manifest)
  target_compile_options(strata-poly PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
target_include_directories(strata-poly PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(strata-poly PRIVATE
  strata_poly_mmq
  strata_kernels
  strata_spec
  strata_quant
  mk12_core
  ${_mk12_gpu_blas}
  CUDA::cudart
  CUDA::cuda_driver
  Threads::Threads
)

option(STRATA_BUILD_TESTS "Build Qwen4 CUDA unit tests" OFF)
if(STRATA_BUILD_TESTS)
  enable_testing()
  add_executable(qwen4_test src/poly/qwen4_test.cu src/poly/qwen4.cu src/poly/kernels.cu)
  target_include_directories(qwen4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qwen4_test PRIVATE strata_kernels ${_mk12_gpu_blas} CUDA::cudart)
  add_test(NAME qwen4_test COMMAND qwen4_test)

  # CPU only: the worker pool, the Aside thread and cpu_experts() against exact ground truth
  add_executable(mk12_cpu_experts_test src/poly/mk12_cpu_experts_test.cpp src/poly/cpu_experts.cpp)
  target_include_directories(mk12_cpu_experts_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(mk12_cpu_experts_test PRIVATE strata_quant mk12_core Threads::Threads)
  if(MSVC)
    target_compile_options(mk12_cpu_experts_test PRIVATE /W4 /WX)
    target_compile_definitions(mk12_cpu_experts_test PRIVATE _CRT_SECURE_NO_WARNINGS)
  endif()
  add_test(NAME mk12_cpu_experts_test COMMAND mk12_cpu_experts_test)

  # CPU only: the four-row dot kernels against the scalar reference, every quant format
  add_executable(cpu_x4_test src/poly/cpu_x4_test.cpp src/poly/cpu_experts.cpp)
  target_include_directories(cpu_x4_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  target_link_libraries(cpu_x4_test PRIVATE strata_quant mk12_core Threads::Threads)
  if(MSVC)
    target_compile_definitions(cpu_x4_test PRIVATE _CRT_SECURE_NO_WARNINGS)
  endif()
  add_test(NAME cpu_x4_test COMMAND cpu_x4_test)
endif()
