#!/usr/bin/env python3
"""Parallel sharded LLVM IR / C++ -> Wasm64 Emscripten build orchestrator.

Thin backward-compatible facade & CLI entrypoint over ``tools/guest_wasm/``.
All public and internal symbols from the historical monolith are re-exported
here so both ``from tools import build_guest_wasm`` and
``python tools/build_guest_wasm.py ...`` remain 100% compatible.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

if __package__:
    from . import guest_wasm as _gw
else:
    import guest_wasm as _gw

# Preserve historical top-level sibling module attributes if inspected.
import artifact_stamps  # noqa: E402, F401
import build_yield  # noqa: E402, F401
import emsdk_locator  # noqa: E402, F401

_MISSING = object()
_SUBMODULES = _gw._SUBMODULES
_SYMBOL_OWNERS = _gw._SYMBOL_OWNERS
__all__ = list(_gw.__all__)

for _name, _owner in _SYMBOL_OWNERS.items():
    globals()[_name] = getattr(_owner, _name)


class _FacadeModule(types.ModuleType):
    """Propagate monkeypatches on ``build_guest_wasm`` into ``guest_wasm`` submodules."""

    def __setattr__(self, name: str, value: object) -> None:
        old_value = self.__dict__.get(name, _MISSING)
        super().__setattr__(name, value)
        owner = _SYMBOL_OWNERS.get(name)
        if owner is not None:
            setattr(owner, name, value)
            setattr(_gw, name, value)
            if old_value is not _MISSING:
                for mod in _SUBMODULES:
                    if mod is not owner and mod.__dict__.get(name) is old_value:
                        setattr(mod, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        owner = _SYMBOL_OWNERS.get(name)
        if owner is not None and hasattr(owner, name):
            delattr(owner, name)


if __name__ != "__main__":
    _self_mod = sys.modules.get(__name__)
    if _self_mod is not None and not isinstance(_self_mod, _FacadeModule):
        _self_mod.__class__ = _FacadeModule


if __name__ == "__main__":
    raise SystemExit(_gw.main())
