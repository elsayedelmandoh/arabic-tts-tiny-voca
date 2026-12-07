"""Fetch the model files from the Hugging Face Hub.

The files are plain downloads (no git-lfs needed). They land in
``models/tiny-voca-arabic-code-switching`` by default and are skipped when
already present, so a second run is offline.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

REPO = "oddadmix/tiny-voca-arabic-code-switching"
REVISION = "main"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "tiny-voca-arabic-code-switching"

# Everything the ONNX path needs. The .pt checkpoint and the safetensors file
# are not on the list: the ONNX graph replaces them.
FILES = [
    "config.json",
    "onnx/model.json",
    "onnx/model.onnx",
    "code/tiny_voca/__init__.py",
    "code/tiny_voca/arabic_frontend.py",
    "code/tiny_voca/config.py",
    "code/tiny_voca/infer.py",
    "code/tiny_voca/model.py",
    "code/tiny_voca/numbers.py",
    "code/tiny_voca/text.py",
    "code/dizione/__init__.py",
    "code/dizione/__main__.py",
    "code/dizione/align.py",
    "code/dizione/convert.py",
    "code/dizione/engine.py",
    "code/dizione/g2p.py",
    "code/dizione/homographs.py",
    "code/dizione/morphology.py",
    "code/dizione/normalize.py",
    "code/dizione/sentence.py",
    "code/dizione/symbols.py",
    "code/dizione/tables.py",
    "code/dizione/LICENSE",
    "phonemizer/align.json",
    "phonemizer/g2p.json",
    "phonemizer/g2p.npz",
    "phonemizer/homographs.json",
    "phonemizer/lexicon.json",
    "phonemizer/lexicon.tsv",
    "phonemizer/sources.json",
    "phonemizer/LICENSE.cmudict",
    "phonemizer/LICENSE.homograph-data",
]
DATA_TXT = [
    "abbreviations", "chat", "endings", "exceptions", "function_words",
    "homograph_fixes", "homograph_rules", "letters", "phrases", "units",
]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as handle:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            handle.write(block)
    tmp.replace(dest)


def ensure(model_dir: str | os.PathLike | None = None, quiet: bool = False) -> Path:
    """Return the model directory, downloading whatever is missing."""
    root = Path(model_dir).expanduser().resolve() if model_dir else DEFAULT_DIR
    wanted = list(FILES) + [f"code/dizione/data/{name}.txt" for name in DATA_TXT]
    missing = [name for name in wanted if not (root / name).exists()]
    for index, name in enumerate(missing, 1):
        if not quiet:
            print(f"[{index}/{len(missing)}] {name}", file=sys.stderr)
        _download(f"{BASE}/{name}", root / name)
    return root
