"""Determinism gate: --deterministic must give the same greedy answer twice.

The engine's default keeps no promise of a repeatable answer: the RAM budget for the experts
outside VRAM is taken from the free RAM at load (Options::ram_experts_mib below -1), that budget
decides which experts the CPU adds in their own pass instead of the card's, and the two paths add
in a different order.  --deterministic fixes the budget, the split, --tail-skip and --defer-rank.

The integration test needs the model and the GPU, so it runs only when DAMASK_DET_MODEL names the
first shard; without it the test skips.  The help test needs only the built binary.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "bin" / "strata-poly.exe"

# A fixed prompt: the same ids every run, short enough to load fast.
PROMPT = "248068,760,1156,6587,264,11346,11,1575,12,49422,10597,8627"


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(EXE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


@pytest.mark.skipif(not EXE.exists(), reason="bin/strata-poly.exe is not built")
def test_help_documents_deterministic() -> None:
    """The flag exists in --help and the old, false recipe is gone from it."""
    out = _run(["--help"], timeout=120)
    text = out.stdout + out.stderr
    assert "--deterministic" in text
    # The v1.1.0 help said STRATA_FREEZE_EXPERTS=1 alone repeated an answer "with --window 1";
    # three runs of that recipe diverged at tokens 60 and 50 (report 01-determinism.md).
    assert "with guesses on, add --window 1" not in text


@pytest.mark.skipif(not EXE.exists(), reason="bin/strata-poly.exe is not built")
@pytest.mark.skipif(
    not os.environ.get("DAMASK_DET_MODEL"),
    reason="DAMASK_DET_MODEL (first model shard) is not set: the run needs the model and the GPU",
)
def test_deterministic_repeats_a_greedy_answer() -> None:
    model = os.environ["DAMASK_DET_MODEL"]
    if not Path(model).exists():
        pytest.skip(f"DAMASK_DET_MODEL does not exist: {model}")

    base = ["--model", model, "--max-context", "32768", "--tokens", PROMPT, "--max-new", "64",
            "--deterministic"]
    first = _run(base, timeout=1800)
    second = _run(base, timeout=1800)
    assert first.returncode == 0, first.stderr[-2000:]
    assert second.returncode == 0, second.stderr[-2000:]

    # The budget the flag sets, not the auto one that moves between runs.
    assert "8192 MiB of RAM" in first.stderr
    assert first.stdout.strip() == second.stdout.strip(), (
        "two --deterministic runs differ:\n"
        f" run 1: {first.stdout.strip()[:400]}\n"
        f" run 2: {second.stdout.strip()[:400]}"
    )
