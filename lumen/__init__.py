"""Lumen — an LLM inference engine.

`LLM` is imported lazily so that `lumen.core` (the pure-Python scheduling
core) stays importable on machines without torch, triton, or a GPU.
"""

from lumen.sampling_params import SamplingParams

__all__ = ["LLM", "SamplingParams"]


def __getattr__(name):
    if name == "LLM":
        from lumen.llm import LLM
        return LLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
