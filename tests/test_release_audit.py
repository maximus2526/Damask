"""Release-readiness audit suite for PStrata-MK repository and built binary."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_EXE = REPO_ROOT / "bin" / "strata-poly.exe"
CMAKE_LISTS = REPO_ROOT / "engine" / "CMakeLists.txt"
CARGO_CONFIG = REPO_ROOT / "engine" / "rust" / "mk12-core" / ".cargo" / "config.toml"
ENGINE_HPP = REPO_ROOT / "engine" / "src" / "poly" / "engine.hpp"
ENGINE_CPP = REPO_ROOT / "engine" / "src" / "poly" / "engine.cpp"
GITIGNORE = REPO_ROOT / ".gitignore"
README_MD = REPO_ROOT / "README.md"

DLL_NOT_FOUND_CODES = {
    -1073741515,  # signed 0xC0000135 (STATUS_DLL_NOT_FOUND)
    0xC0000135,   # unsigned 0xC0000135 (3221225781)
}

REQUIRED_HELP_FLAGS = (
    "--dflash2",
    "--basinkv",
    "--vram-pool",
    "--tail-skip",
    "--defer-rank",
    "--kv",
    "--max-context",
    "--threads",
    "--stage-ring",
)

FORBIDDEN_LEGACY_SM = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")

SECRET_PATTERNS = {
    "huggingface_token": re.compile(rb"\bhf_[A-Za-z0-9]{20,}\b"),
    "openai_sk_token": re.compile(rb"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    "github_pat": re.compile(rb"\bghp_[A-Za-z0-9]{20,}\b"),
    "aws_access_key": re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
}


def _find_cuobjdump() -> Path | None:
    """Locate a CUDA 13.0+ cuobjdump.exe (Blackwell sm_120 aware), falling back to PATH."""
    candidates: list[Path] = []
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.is_dir():
        for version_dir in sorted(cuda_root.glob("v*"), reverse=True):
            exe = version_dir / "bin" / "cuobjdump.exe"
            if exe.is_file():
                candidates.append(exe)
    cuda_env = os.environ.get("CUDA_PATH")
    if cuda_env:
        exe = Path(cuda_env) / "bin" / "cuobjdump.exe"
        if exe.is_file() and exe not in candidates:
            candidates.append(exe)
    which_exe = shutil.which("cuobjdump")
    if which_exe:
        exe = Path(which_exe)
        if exe.is_file() and exe not in candidates:
            candidates.append(exe)

    # Prefer a cuobjdump whose --version is >= 13.0 so sm_120 cubins parse cleanly.
    for exe in candidates:
        res = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        m = re.search(r"release\s+(\d+)\.(\d+)", res.stdout + res.stderr)
        if m and int(m.group(1)) >= 13:
            return exe
    return candidates[0] if candidates else None


def _extract_options_struct_body(hpp_text: str) -> str:
    """Extract the `struct Options { ... };` block from engine.hpp."""
    m = re.search(r"struct\s+Options\s*\{(?P<body>.*?)\n\};", hpp_text, re.DOTALL)
    assert m is not None, "Could not locate `struct Options { ... };` in engine.hpp"
    return m.group("body")


def _git_tracked_files() -> list[Path]:
    res = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return [
        REPO_ROOT / rel
        for rel in res.stdout.decode("utf-8", errors="replace").split("\0")
        if rel
    ]


# ---------------------------------------------------------------------------
# 1. Binary Smoke & Flags Test
# ---------------------------------------------------------------------------


def _missing(what: str) -> None:
    """Skip when a build product is absent, unless PSTRATA_RELEASE=1 says this run audits a release: then fail."""
    if os.environ.get("PSTRATA_RELEASE") == "1":
        pytest.fail(f"{what} (PSTRATA_RELEASE=1: a release audit cannot skip this)")
    pytest.skip(what)


def test_binary_smoke_and_help_flags() -> None:
    """strata-poly.exe --help runs without DLL errors and prints all MK-12Strata flags."""
    if not BIN_EXE.is_file():
        _missing(f"Built binary not present: {BIN_EXE}")

    proc = subprocess.run(
        [str(BIN_EXE), "--help"],
        cwd=BIN_EXE.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )

    assert proc.returncode not in DLL_NOT_FOUND_CODES, (
        f"strata-poly.exe crashed with Windows DLL not found (exit={proc.returncode:#x}): "
        f"{proc.stderr}"
    )
    assert 0 <= proc.returncode < 0x80000000, (
        f"strata-poly.exe exited with abnormal Windows/NTSTATUS code {proc.returncode:#x}"
    )

    combined = proc.stdout + "\n" + proc.stderr
    assert "usage: strata-poly" in combined, "Expected `usage: strata-poly` banner in --help output"
    missing = [flag for flag in REQUIRED_HELP_FLAGS if flag not in combined]
    assert not missing, f"Missing flags in --help output: {missing}"


# ---------------------------------------------------------------------------
# 2. CUDA sm_120-Only Binary Audit
# ---------------------------------------------------------------------------


def test_cuda_sm120_only_embedded_cubins() -> None:
    """cuobjdump --list-elf must show only sm_120 / sm_120a cubins and zero legacy SMs."""
    if not BIN_EXE.is_file():
        _missing(f"Built binary not present: {BIN_EXE}")
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        _missing("cuobjdump.exe not found on machine")

    proc = subprocess.run(
        [str(cuobjdump), "--list-elf", str(BIN_EXE)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{cuobjdump} --list-elf failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
    )

    elf_lines = [
        line.strip()
        for line in proc.stdout.splitlines()
        if line.strip().startswith("ELF file")
    ]
    assert elf_lines, f"No ELF cubin entries found in cuobjdump output:\n{proc.stdout}"

    non_sm120: list[str] = []
    for line in elf_lines:
        for legacy in FORBIDDEN_LEGACY_SM:
            assert legacy not in line, f"Forbidden legacy SM {legacy} found in {line}"
        if not re.search(r"\.sm_120a?\.cubin$", line):
            non_sm120.append(line)

    assert not non_sm120, f"Found non-sm_120 cubin entries: {non_sm120}"


# ---------------------------------------------------------------------------
# 3. CMake sm_120 & znver3 Audit
# ---------------------------------------------------------------------------


def test_cmake_targets_sm120_and_links_mk12_core() -> None:
    """engine/CMakeLists.txt targets sm_120 / 120a-real only and links mk12_core."""
    text = CMAKE_LISTS.read_text(encoding="utf-8")

    assert re.search(r"set\s*\(\s*CMAKE_CUDA_ARCHITECTURES\s+120\b", text), (
        "CMakeLists.txt must default CMAKE_CUDA_ARCHITECTURES to 120"
    )
    assert re.search(r'CUDA_ARCHITECTURES\s+"120a-real"', text), (
        "CMakeLists.txt must configure Blackwell 120a-real targets"
    )
    assert re.search(r"add_library\s*\(\s*mk12_core\s+STATIC\s+IMPORTED", text), (
        "CMakeLists.txt must declare imported static library mk12_core"
    )
    assert re.search(
        r"target_link_libraries\s*\(\s*strata-poly\b[^)]*\bmk12_core\b",
        text,
        re.DOTALL,
    ), "strata-poly executable must link mk12_core"

    arch_settings = re.findall(
        r"(?:CMAKE_CUDA_ARCHITECTURES|CUDA_ARCHITECTURES)\s+\"?([0-9a-zA-Z_;-]+)\"?",
        text,
    )
    for arch in arch_settings:
        for bad in ("75", "80", "86", "89", "90"):
            assert bad not in arch, f"Legacy CUDA arch {bad} found in CMakeLists.txt: {arch}"


def test_cargo_config_targets_znver3() -> None:
    """engine/rust/mk12-core/.cargo/config.toml sets target-cpu=znver3."""
    text = CARGO_CONFIG.read_text(encoding="utf-8")
    assert "target-cpu=znver3" in text, "Cargo config must set -C target-cpu=znver3"
    for feat in ("+avx2", "+fma", "+f16c", "+bmi1", "+bmi2"):
        assert feat in text, f"Expected Zen 3 target-feature {feat} in {CARGO_CONFIG}"


# ---------------------------------------------------------------------------
# 4. Hardware Defaults Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "expected_rhs"),
    [
        ("max_context", "32768"),
        ("threads", "12"),
        ("vram_pool", "true"),
        ("stage_ring", "true"),
        ("tail_skip", "4"),
        ("defer_rank", "4"),
        ("kv_format", "KvFmt::kQ8_0"),
        ("lock_experts", "false"),
        ("basinkv", "false"),
    ],
)
def test_engine_hpp_mk12strata_defaults(field: str, expected_rhs: str) -> None:
    """struct Options in engine.hpp hard-wires MK-12Strata hardware defaults."""
    body = _extract_options_struct_body(ENGINE_HPP.read_text(encoding="utf-8"))
    pattern = re.compile(rf"\b{re.escape(field)}\s*=\s*{re.escape(expected_rhs)}\s*;")
    assert pattern.search(body), (
        f"Expected `Options::{field} = {expected_rhs};` in {ENGINE_HPP}"
    )


def test_basinkv_auto_switches_q8_0_kv_to_fp16() -> None:
    """engine.cpp auto-switches default kQ8_0 KV to kFp16 when --basinkv is enabled."""
    cpp = ENGINE_CPP.read_text(encoding="utf-8")
    assert "o.kv_format == KvFmt::kQ8_0" in cpp and "o.kv_format = KvFmt::kFp16" in cpp, (
        "Expected BasinKV auto-switch from KvFmt::kQ8_0 to KvFmt::kFp16 in engine.cpp"
    )


# ---------------------------------------------------------------------------
# 5. Repo Strip & Security Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample_path",
    [
        "bin/strata-poly.exe",
        "data/expert-profile.txt",
        "engine/build/CMakeCache.txt",
        "engine/rust/mk12-core/target/release/mk12_core.lib",
        "target/release/mk12_core.lib",
        "custom/qwen4-UD-Q4_K_XL.gguf",
        "custom/model.safetensors",
    ],
)
def test_gitignore_ignores_release_and_model_artifacts(sample_path: str) -> None:
    """git check-ignore confirms bin/, data/, engine/build/, target/, *.gguf, *.safetensors are ignored."""
    assert GITIGNORE.is_file(), ".gitignore must exist"
    proc = subprocess.run(
        ["git", "check-ignore", "--no-index", "-v", sample_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Path `{sample_path}` is NOT ignored by .gitignore "
        f"(git check-ignore rc={proc.returncode})"
    )


def test_no_tracked_files_contain_leaked_secrets_or_model_blobs() -> None:
    """Scan all git-tracked files for leaked API keys/tokens and large weight blobs."""
    tracked = _git_tracked_files()
    assert tracked, "git ls-files returned no files"

    findings: list[str] = []
    forbidden_tracked_blobs: list[str] = []
    for path in tracked:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.suffix.lower() in {".gguf", ".safetensors", ".exe", ".dll", ".lib", ".pdb"}:
            forbidden_tracked_blobs.append(rel)
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\x00" in data[:4096]:
            continue  # skip binary files
        for kind, regex in SECRET_PATTERNS.items():
            for match in regex.finditer(data):
                snippet = match.group(0).decode("ascii", errors="replace")
                findings.append(f"{rel}: {kind} ({snippet[:12]}...)")

    assert not forbidden_tracked_blobs, (
        f"Tracked binary/model artifacts found in git: {forbidden_tracked_blobs}"
    )
    assert not findings, f"Potential leaked secrets found in tracked files: {findings}"


def test_readme_credits_and_hardware_mentions() -> None:
    """README.md credits PolyStrata and documents target hardware & Pi GUI."""
    readme = README_MD.read_text(encoding="utf-8")
    for required in ("PolyStrata", "Qwen4-35B-A3B", "RTX 5070", "Ryzen 9 5900X", "Pi GUI"):
        assert required in readme, f"README.md is missing required mention: {required}"
