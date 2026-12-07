"""The model's text front end, imported without PyTorch.

``tiny_voca/__init__.py`` imports the torch model, so ``import tiny_voca.text``
normally drags PyTorch in. The front end itself is pure Python plus CATT, so
this module registers ``tiny_voca`` as a namespace-like stub whose ``__path__``
points at the downloaded source directory. Python then imports
``tiny_voca.text`` and its sibling modules directly and never runs the
package ``__init__``. ``import torch`` stays false.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

_setup_for: str | None = None


def setup(model_dir: str | os.PathLike) -> None:
    """Point the front end at ``model_dir``. Safe to call more than once."""
    global _setup_for
    root = Path(model_dir).resolve()
    code_dir = str(root / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    os.environ["DIZIONE_DATA"] = str(root / "phonemizer")

    package = sys.modules.get("tiny_voca")
    if package is None or not getattr(package, "__path__", None):
        stub = types.ModuleType("tiny_voca")
        stub.__path__ = [str(root / "code" / "tiny_voca")]
        stub.__doc__ = "stub package: front end only, no torch"
        sys.modules["tiny_voca"] = stub
    _setup_for = str(root)


def text_module():
    """The ``tiny_voca.text`` module (phonemize, NothingToPronounce)."""
    if _setup_for is None:
        raise RuntimeError("call frontend.setup(model_dir) first")
    from tiny_voca import text

    return text
