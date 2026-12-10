"""Backbones and EMA utilities for flow models."""

from importlib import import_module

__all__ = ["dit", "ema"]


def __getattr__(name):
    if name in ("dit", "ema"):
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
