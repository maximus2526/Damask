"""Deterministic verification suite for Damask launchers, CMake deps, PowerShell ASTs, and Rust<->C ABI."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUST_SRC_DIR = ROOT / "engine" / "rust" / "mk12-core" / "src"
RUST_LIB_RS = RUST_SRC_DIR / "lib.rs"
C_HEADER = ROOT / "engine" / "include" / "strata" / "mk12_core.h"
CMAKE_LISTS = ROOT / "engine" / "CMakeLists.txt"
WIN_DIR = ROOT / "win"

REQUIRED_LAUNCHERS = (
    "mk12-build.bat",
    "mk12-run.bat",
    "Damask-START.bat",
    "win/start-damask.cmd",
    "win/start-qwen4.ps1",
    "win/stop-damask.cmd",
    "win/pi-gui-damask.cmd",
    "win/create-desktop-shortcuts.ps1",
)


# ---------------------------------------------------------------------------
# Helpers: Rust & C ABI parsers
# ---------------------------------------------------------------------------


def _strip_comments(text: str) -> str:
    """Remove // line comments and /* ... */ block comments."""
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _split_params(param_str: str) -> list[str]:
    """Split a comma-separated parameter list at top-level parentheses."""
    s = param_str.strip()
    if not s or s == "void":
        return []
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(s):
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        elif ch == "," and depth == 0:
            item = s[start:idx].strip()
            if item:
                parts.append(item)
            start = idx + 1
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_c_type(ty: str) -> str:
    """Normalize whitespace and pointer spacing in a C type string."""
    compact = " ".join(ty.strip().split())
    compact = re.sub(r"\s*\*\s*", "*", compact)
    return compact


def _rust_type_to_c(ty: str) -> str:
    """Map a Rust FFI type expression to its normalized C header equivalent."""
    t = " ".join(ty.strip().split())
    scalar_map = {
        "": "void",
        "()": "void",
        "i8": "int8_t",
        "u8": "uint8_t",
        "i16": "int16_t",
        "u16": "uint16_t",
        "i32": "int32_t",
        "u32": "uint32_t",
        "i64": "int64_t",
        "u64": "uint64_t",
        "usize": "size_t",
        "f32": "float",
        "f64": "double",
        "c_void": "void",
        "Mk12Pool": "Mk12Pool",
        "Mk12Aside": "Mk12Aside",
        "Mk12TaskFn": "Mk12TaskFn",
        "Mk12VoidFn": "Mk12VoidFn",
    }
    if t in scalar_map:
        return scalar_map[t]
    if t.startswith("*const "):
        inner = _rust_type_to_c(t[len("*const ") :])
        if inner in {"Mk12Pool", "Mk12Aside"}:
            return f"const {inner}*"
        return f"const {inner}*"
    if t.startswith("*mut "):
        inner = _rust_type_to_c(t[len("*mut ") :])
        return f"{inner}*"
    raise AssertionError(f"Unmapped Rust FFI type: {ty!r}")


def _parse_rust_exports(rust_text: str) -> dict[str, tuple[list[str], str]]:
    """Parse all `#[no_mangle] pub [unsafe] extern "C" fn` exports from lib.rs."""
    cleaned = _strip_comments(rust_text)
    pattern = re.compile(
        r"#\[\s*no_mangle\s*\]\s*"
        r"pub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*"
        r"\(([^)]*)\)\s*"
        r"(?:->\s*([^{]+?))?\s*\{",
        flags=re.DOTALL,
    )
    exports: dict[str, tuple[list[str], str]] = {}
    for match in pattern.finditer(cleaned):
        name, raw_params, raw_ret = match.groups()
        assert name not in exports, f"Duplicate Rust #[no_mangle] symbol: {name}"
        param_types: list[str] = []
        for p in _split_params(raw_params):
            assert ":" in p, f"Malformed Rust parameter {p!r} in {name}"
            _, p_ty = p.split(":", 1)
            param_types.append(_normalize_c_type(_rust_type_to_c(p_ty)))
        ret_type = _normalize_c_type(_rust_type_to_c(raw_ret or "()"))
        exports[name] = (param_types, ret_type)
    return exports


def _extract_c_extern_block(header_text: str) -> str:
    """Extract the body of `extern "C" { ... }` from mk12_core.h."""
    cleaned = _strip_comments(header_text)
    lines = [ln for ln in cleaned.splitlines() if not ln.lstrip().startswith("#")]
    joined = "\n".join(lines)
    m = re.search(r'extern\s+"C"\s*\{(.*)\}', joined, flags=re.DOTALL)
    assert m is not None, 'Could not find `extern "C" { ... }` block in mk12_core.h'
    return m.group(1)


def _parse_c_declarations(header_text: str) -> dict[str, tuple[list[str], str]]:
    """Parse all C function declarations inside `extern "C" { ... }` in mk12_core.h."""
    body = _extract_c_extern_block(header_text)
    decl_pattern = re.compile(
        r"^\s*(?!typedef\b)"
        r"(.+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*"
        r"\(([^)]*)\)\s*$",
        flags=re.DOTALL,
    )
    decls: dict[str, tuple[list[str], str]] = {}
    for stmt in body.split(";"):
        stmt = stmt.strip()
        if not stmt or stmt.startswith("typedef "):
            continue
        m = decl_pattern.match(stmt)
        assert m is not None, f"Failed to parse C declaration statement: {stmt!r}"
        raw_ret, name, raw_params = m.groups()
        assert name not in decls, f"Duplicate C declaration: {name}"
        param_types: list[str] = []
        for p in _split_params(raw_params):
            # Split parameter type from parameter name (last identifier token)
            pm = re.match(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)$", p.strip())
            assert pm is not None, f"Malformed C parameter {p!r} in {name}"
            param_types.append(_normalize_c_type(pm.group(1)))
        decls[name] = (param_types, _normalize_c_type(raw_ret))
    return decls


def _run_powershell_ast_parse(ps1_paths: list[Path]) -> list[dict[str, object]]:
    """Use PowerShell's Language.Parser::ParseFile on every given .ps1 path."""
    path_literals = ", ".join(f"'{str(p).replace(chr(39), chr(39) * 2)}'" for p in ps1_paths)
    ps_script = (
        "$ErrorActionPreference = 'Stop'; "
        f"$files = @({path_literals}); "
        "$results = foreach ($f in $files) { "
        "  $tokens = $null; $errors = $null; "
        "  [void][System.Management.Automation.Language.Parser]::ParseFile($f, [ref]$tokens, [ref]$errors); "
        "  [PSCustomObject]@{ "
        "    path = $f; "
        "    token_count = @($tokens).Count; "
        "    errors = @($errors | ForEach-Object { "
        "      [PSCustomObject]@{ line = $_.Extent.StartLineNumber; col = $_.Extent.StartColumnNumber; message = $_.Message } "
        "    }) "
        "  } "
        "}; "
        "$results | ConvertTo-Json -Depth 4 -Compress"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"PowerShell AST check failed: {proc.stderr}\n{proc.stdout}"
    parsed = json.loads(proc.stdout)
    return parsed if isinstance(parsed, list) else [parsed]


# ---------------------------------------------------------------------------
# 1. Rust <-> C Header ABI Sync Guard
# ---------------------------------------------------------------------------


def test_rust_no_mangle_exports_only_in_lib_rs() -> None:
    """Every #[no_mangle] symbol in mk12-core must live in lib.rs and parse cleanly."""
    rs_files = sorted(RUST_SRC_DIR.rglob("*.rs"))
    assert RUST_LIB_RS in rs_files
    for rs_file in rs_files:
        if rs_file == RUST_LIB_RS:
            continue
        text = _strip_comments(rs_file.read_text(encoding="utf-8"))
        assert "#[no_mangle]" not in text, f"Unexpected #[no_mangle] outside lib.rs: {rs_file}"

    lib_text = RUST_LIB_RS.read_text(encoding="utf-8")
    raw_no_mangle_count = len(re.findall(r"#\[\s*no_mangle\s*\]", _strip_comments(lib_text)))
    exports = _parse_rust_exports(lib_text)
    assert raw_no_mangle_count > 0
    assert len(exports) == raw_no_mangle_count, (
        f"Parsed {len(exports)} Rust exports, expected {raw_no_mangle_count} matching #[no_mangle]"
    )


def test_rust_c_abi_symbol_set_exact_match() -> None:
    """Every Rust #[no_mangle] export in lib.rs must be declared in mk12_core.h and vice versa."""
    rust_exports = _parse_rust_exports(RUST_LIB_RS.read_text(encoding="utf-8"))
    c_decls = _parse_c_declarations(C_HEADER.read_text(encoding="utf-8"))

    rust_names = set(rust_exports)
    c_names = set(c_decls)

    missing_in_header = sorted(rust_names - c_names)
    stale_in_header = sorted(c_names - rust_names)
    assert not missing_in_header, f"Exported in lib.rs but missing in mk12_core.h: {missing_in_header}"
    assert not stale_in_header, f"Declared in mk12_core.h but missing in lib.rs: {stale_in_header}"


def test_rust_c_abi_signatures_match() -> None:
    """Parameter counts, parameter types, and return types must match 1:1 between Rust and C."""
    rust_exports = _parse_rust_exports(RUST_LIB_RS.read_text(encoding="utf-8"))
    c_decls = _parse_c_declarations(C_HEADER.read_text(encoding="utf-8"))

    for name, (rust_params, rust_ret) in sorted(rust_exports.items()):
        assert name in c_decls, f"Missing declaration in mk12_core.h: {name}"
        c_params, c_ret = c_decls[name]
        assert rust_ret == c_ret, f"{name} return type mismatch: Rust={rust_ret!r} vs C={c_ret!r}"
        assert len(rust_params) == len(c_params), (
            f"{name} arity mismatch: Rust={len(rust_params)} vs C={len(c_params)}"
        )
        for idx, (rp, cp) in enumerate(zip(rust_params, c_params)):
            assert rp == cp, f"{name} arg[{idx}] type mismatch: Rust={rp!r} vs C={cp!r}"


def test_c_header_guards_and_opaque_typedefs() -> None:
    """mk12_core.h must include standard guards, C++ extern wrapper, and opaque/callback typedefs."""
    header = C_HEADER.read_text(encoding="utf-8")
    assert "#pragma once" in header
    assert "#include <stddef.h>" in header
    assert "#include <stdint.h>" in header
    assert "#ifdef __cplusplus" in header
    assert 'extern "C" {' in header
    for typedef_snippet in (
        "typedef struct Mk12Pool Mk12Pool;",
        "typedef void (*Mk12TaskFn)(int32_t task_idx, void* ctx);",
        "typedef struct Mk12Aside Mk12Aside;",
        "typedef void (*Mk12VoidFn)(void* ctx);",
    ):
        assert typedef_snippet in header, f"Missing expected typedef in mk12_core.h: {typedef_snippet}"


# ---------------------------------------------------------------------------
# 2. CMake Dependency Guard
# ---------------------------------------------------------------------------


def test_cmake_mk12_core_depends_on_all_rust_sources() -> None:
    """Every .rs file in engine/rust/mk12-core/src/ must appear in CMakeLists.txt mk12_core DEPENDS."""
    cmake_text = CMAKE_LISTS.read_text(encoding="utf-8")
    m = re.search(
        r'add_custom_command\s*\(\s*OUTPUT\s+"\$\{MK12_RUST_LIB\}"(.*?)\)',
        cmake_text,
        flags=re.DOTALL,
    )
    assert m is not None, 'Could not find `add_custom_command(OUTPUT "${MK12_RUST_LIB}" ...)` in CMakeLists.txt'
    cmd_body = m.group(1)

    dep_match = re.search(r"\bDEPENDS\b(.*?)(?:\bCOMMENT\b|$)", cmd_body, flags=re.DOTALL)
    assert dep_match is not None, "mk12_core custom command is missing DEPENDS clause"
    raw_deps = re.findall(r'"([^"]+)"', dep_match.group(1))
    assert raw_deps, "No quoted dependencies found in mk12_core DEPENDS"

    rust_crate_root = RUST_SRC_DIR.parent
    assert (rust_crate_root / "Cargo.toml").is_file()

    prefix = "${MK12_RUST_DIR}/"
    declared_rel_paths: set[str] = set()
    for dep in raw_deps:
        assert dep.startswith(prefix), f"Unexpected dependency path format in mk12_core DEPENDS: {dep!r}"
        rel = dep[len(prefix) :]
        declared_rel_paths.add(rel)
        assert (rust_crate_root / rel).is_file(), f"Stale/non-existent path in mk12_core DEPENDS: {rel}"

    assert "Cargo.toml" in declared_rel_paths, "Cargo.toml must be listed in mk12_core DEPENDS"

    actual_rs_rel_paths = {
        p.relative_to(rust_crate_root).as_posix() for p in RUST_SRC_DIR.rglob("*.rs")
    }
    assert actual_rs_rel_paths, f"No .rs files found under {RUST_SRC_DIR}"

    missing_rs = sorted(actual_rs_rel_paths - declared_rel_paths)
    assert not missing_rs, f"Rust source files missing from CMakeLists.txt mk12_core DEPENDS: {missing_rs}"

    assert "add_custom_target(mk12_core_build ALL DEPENDS" in cmake_text
    assert "add_dependencies(mk12_core mk12_core_build)" in cmake_text


# ---------------------------------------------------------------------------
# 3. PowerShell AST Validation
# ---------------------------------------------------------------------------


def test_all_win_ps1_files_have_zero_ast_syntax_errors() -> None:
    """Every .ps1 script under win/ must parse cleanly via PowerShell Parser::ParseFile."""
    ps1_files = sorted(WIN_DIR.rglob("*.ps1"))
    assert ps1_files, f"Expected at least one .ps1 file under {WIN_DIR}"

    results = _run_powershell_ast_parse(ps1_files)
    assert len(results) == len(ps1_files)
    for item in results:
        assert item["token_count"] > 0, f"Empty token stream for {item['path']}"
        assert item["errors"] == [], f"PowerShell syntax errors in {item['path']}: {item['errors']}"


def test_powershell_ast_parser_detects_syntax_error_negative_control(tmp_path: Path) -> None:
    """Sanity check that the PowerShell AST parser catches broken syntax."""
    broken = tmp_path / "broken_syntax.ps1"
    broken.write_text("function Foo { if ($true) { Write-Host 'unclosed' \n", encoding="utf-8")
    results = _run_powershell_ast_parse([broken])
    assert len(results) == 1
    assert len(results[0]["errors"]) > 0


# ---------------------------------------------------------------------------
# 4. Launcher & Batch Consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel_path", REQUIRED_LAUNCHERS)
def test_launcher_file_exists_and_nonempty(rel_path: str) -> None:
    """All expected root and win/ launcher files must exist and be non-empty."""
    path = ROOT / rel_path
    assert path.is_file(), f"Missing launcher file: {rel_path}"
    assert path.stat().st_size > 0, f"Empty launcher file: {rel_path}"


def test_cuda13_bin_x64_runtime_dll_handling() -> None:
    """Both mk12-build.bat and mk12-run.bat must handle CUDA 13 bin\\x64 runtime DLLs."""
    build_bat = (ROOT / "mk12-build.bat").read_text(encoding="utf-8")
    run_bat = (ROOT / "mk12-run.bat").read_text(encoding="utf-8")

    # Both scripts target CUDA 13.x versions
    for ver in ("v13.2", "v13.1", "v13.0"):
        assert ver in build_bat, f"mk12-build.bat missing CUDA {ver} lookup"
        assert ver in run_bat, f"mk12-run.bat missing CUDA {ver} lookup"

    # mk12-build.bat copies CUDA 13 runtime DLLs from bin\x64 into bin\
    for dll in ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"):
        assert f'bin\\x64\\{dll}" bin\\' in build_bat, (
            f"mk12-build.bat must copy CUDA 13 bin\\x64\\{dll} into bin\\"
        )

    # mk12-run.bat prepends CUDA 13 bin\x64 to PATH before launching server.py
    assert r"CUDA\%%V\bin\x64" in run_bat
    assert re.search(
        r'set\s+"PATH=C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\%%V\\bin\\x64;',
        run_bat,
    ), "mk12-run.bat must prepend CUDA 13 bin\\x64 to PATH"


def test_start_qwen4_model_context_vision_wizard() -> None:
    """start-qwen4.ps1: unique model/context keys, both quant finders, the abliterated build, DFlash2, BasinKV, vision modes."""
    ps1_text = (WIN_DIR / "start-qwen4.ps1").read_text(encoding="utf-8")
    start_cmd_text = (WIN_DIR / "start-damask.cmd").read_text(encoding="utf-8")
    run_bat = (ROOT / "mk12-run.bat").read_text(encoding="utf-8")

    models = re.findall(r"(?m)^    @\{ Key = '([^']+)'; Label = '[^']*'; Path = (\$\w+) \}", ps1_text)
    assert len(models) >= 3, f"Expected 3 model entries, found {models}"
    model_keys = [k for k, _ in models]
    assert len(model_keys) == len(set(model_keys)), f"Duplicate model keys: {model_keys}"
    assert any(p == "$q4Path" for _, p in models), "No model entry uses $q4Path"
    assert any(p == "$iq4Path" for _, p in models), "No model entry uses $iq4Path"
    assert any(p == "$ablPath" for _, p in models), "No uncensored entry uses $ablPath"

    contexts = re.findall(r"(?m)^    @\{ Key = '([^']+)'; Label = '[^']*'; Ctx = (\d+); Extra = @\(([^)]*)\) \}", ps1_text)
    ctx = {k: (int(c), e) for k, c, e in contexts}
    assert len(ctx) == len(contexts), f"Duplicate context keys: {[c[0] for c in contexts]}"
    assert {"32k", "64k", "128k"} <= set(ctx), f"Missing contexts: {sorted(ctx)}"
    assert ctx["32k"][0] == 32768 and ctx["64k"][0] == 65536
    assert "'--basinkv'" in ctx["128k"][1]
    assert "df2" not in ctx, "DFlash2 must be added only when the drafter is found"

    assert "Find-Qwen4Shard -QuantTag 'Q4_K_XL' -EnvVar 'DAMASK_QWEN4_Q4'" in ps1_text
    assert "Find-Qwen4Shard -QuantTag 'IQ4_XS' -EnvVar 'DAMASK_QWEN4_IQ4'" in ps1_text
    assert "-Abliterated" in ps1_text and "$ablPath" in ps1_text
    assert "function Find-DFlash2" in ps1_text and "DAMASK_DFLASH2" in ps1_text
    assert "if ($df2Path)" in ps1_text

    # pictures: mmproj discovery, the reader program and the four modes
    assert "function Find-Mmproj" in ps1_text and "mmproj" in ps1_text
    assert "strata-vision.exe" in ps1_text
    assert "--vision" in ps1_text and "--vision" in run_bat
    for mode in ("off", "cpu", "ram", "gpu"):
        assert re.search(rf"'{mode}'", ps1_text), f"vision mode {mode} not offered"

    # every preset a batch file documents must name an existing model and context
    documented = re.findall(r"start-damask\.cmd\s+([a-z0-9]+-[a-z0-9]+)\b", start_cmd_text)
    assert documented, "Expected documented preset choices in start-damask.cmd"
    for choice in documented:
        mk, _, ck = choice.partition("-")
        assert mk in model_keys, f"start-damask.cmd documents unknown model {mk!r} in {choice!r}"
        assert ck in ctx or ck == "df2", f"start-damask.cmd documents unknown context {ck!r} in {choice!r}"

    # extras (vision, dflash2, basinkv) reach mk12-run.bat through the splat
    assert re.search(r"&\s*\$runBat\s+\$modelPath\s+\$context\.Ctx\s+@extraArgs", ps1_text), \
        "start-qwen4.ps1 must splat @extraArgs into mk12-run.bat"


def test_launcher_cross_references_and_server_paths_exist() -> None:
    """Wrapper batch scripts, desktop shortcut targets, and server/tokenizer Python scripts must exist."""
    root_start = (ROOT / "Damask-START.bat").read_text(encoding="utf-8")
    assert r'win\start-damask.cmd' in root_start

    start_cmd = (WIN_DIR / "start-damask.cmd").read_text(encoding="utf-8")
    assert "start-qwen4.ps1" in start_cmd

    shortcuts_ps1 = (WIN_DIR / "create-desktop-shortcuts.ps1").read_text(encoding="utf-8")
    for target in (
        r"win\start-damask.cmd",
        r"win\stop-damask.cmd",
        r"win\pi-gui-damask.cmd",
    ):
        assert target in shortcuts_ps1, f"create-desktop-shortcuts.ps1 missing target {target}"
        assert (ROOT / target).is_file(), f"Shortcut target does not exist: {target}"

    run_bat = (ROOT / "mk12-run.bat").read_text(encoding="utf-8")
    for script_rel in (r"terminal\tools\strata_tokenizer.py", r"terminal\serve\server.py"):
        assert script_rel in run_bat, f"mk12-run.bat missing reference to {script_rel}"
        assert (ROOT / script_rel).is_file(), f"Referenced script missing: {script_rel}"


def test_mk12_run_no_args_exits_nonzero_prints_usage_no_side_effects() -> None:
    """Running mk12-run.bat with no args must exit non-zero, print usage cleanly, and create no files."""
    before_entries = {p.name for p in ROOT.iterdir()}
    data_dir_existed = (ROOT / "data").exists()

    proc = subprocess.run(
        # by its full path: with NoDefaultCurrentDirectoryInExePath set, cmd.exe does not look in the working directory
        ["cmd.exe", "/d", "/c", str(ROOT / "mk12-run.bat")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    after_entries = {p.name for p in ROOT.iterdir()}
    assert after_entries == before_entries, (
        f"mk12-run.bat without args mutated workspace root: added={after_entries - before_entries}, "
        f"removed={before_entries - after_entries}"
    )
    if not data_dir_existed:
        assert not (ROOT / "data").exists(), "mk12-run.bat without args must not create data/"

    assert proc.returncode == 1, f"Expected exit code 1, got {proc.returncode}"
    assert proc.stderr.strip() == "", f"Unexpected stderr on no-arg usage output: {proc.stderr!r}"
    assert "Usage: mk12-run.bat <path-to-Qwen4-shard-1.gguf>" in proc.stdout
    for expected_line in (
        "--threads 12",
        "--vram-pool",
        "--kv q8_0",
        "--tail-skip 4",
        "--defer-rank 4",
        "--stage-ring 1",
    ):
        assert expected_line in proc.stdout, f"Missing usage line {expected_line!r} in mk12-run.bat output"


def test_mk12_run_wraps_extra_flags_for_basinkv_and_dflash2() -> None:
    """mk12-run.bat arg loop must cleanly wrap standalone and paired flags as --engine-arg."""
    run_bat = (ROOT / "mk12-run.bat").read_text(encoding="utf-8")
    assert 'if /I "!ARG:~0,13!"=="--engine-arg="' in run_bat
    assert 'else if /I "!ARG!"=="--engine-arg"' in run_bat
    assert "set EXTRA=!EXTRA! --engine-arg \"!ARG!\"" in run_bat
    usage_block = run_bat.replace("\r\n", "\n").split("if \"%~1\"==\"\"", 1)[1].split("\n)\n", 1)[0]
    assert "exit /b 1" in usage_block, "the no-argument usage block must end with exit /b 1"
    assert "exit /b 0" not in usage_block
