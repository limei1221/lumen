"""The scheduling core must stay importable without torch, triton, or a GPU.

This is the boundary that makes the rest of the suite runnable in CI, so it is
enforced rather than documented.
"""
import os
import pathlib
import subprocess
import sys

REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)


def _run(code):
    """Run `code` in a clean interpreter that can import lumen from the repo."""
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    return subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True, env=env)

BLOCKED = ("torch", "triton", "flash_attn", "transformers")

SCRIPT = """
import builtins, sys
BLOCKED = {blocked!r}
_real = builtins.__import__
def guard(name, *a, **k):
    if name.split(".")[0] in BLOCKED:
        raise ImportError("blocked: " + name)
    return _real(name, *a, **k)
builtins.__import__ = guard

import lumen
from lumen.core.scheduler import Scheduler
from lumen.core.block_manager import BlockManager
from lumen.core.sequence import Sequence
from lumen.sampling_params import SamplingParams
print("ok")
"""


def test_core_imports_without_gpu_stack():
    proc = _run(SCRIPT.format(blocked=set(BLOCKED)))
    assert proc.returncode == 0, (
        "lumen.core gained a GPU dependency:\n" + proc.stdout + proc.stderr)
    assert "ok" in proc.stdout


def test_importing_lumen_does_not_load_torch():
    """`import lumen` must stay lazy — LLM pulls the GPU stack only on access."""
    proc = _run(
        "import sys, lumen; "
        "assert 'torch' not in sys.modules, 'import lumen eagerly loaded torch'; "
        "print('ok')")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok" in proc.stdout
