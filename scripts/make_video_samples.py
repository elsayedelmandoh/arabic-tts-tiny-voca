"""Turn samples/*.wav into samples/*.mp4 with a still cover, for inline playback.

GitHub strips <audio> tags from README files, so the samples are published as MP4
(H.264 + AAC) with a static cover image and embedded in the README with
<video controls>. The wav files stay next to them for download.

Needs Pillow, an Arabic font that also has Latin glyphs (set TTS_COVER_FONT to one,
e.g. Amiri), and ffmpeg on PATH. None of that is needed to run the model:

    pip install pillow
    python scripts/make_video_samples.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

W, H = 1280, 720
BG = (15, 23, 32)
FG = (242, 245, 247)
DIM = (124, 139, 154)
ACCENT = (77, 163, 255)
FONT_DIR = Path("/usr/share/fonts/truetype/noto")
LATIN = FONT_DIR / "NotoSans-Regular.ttf"
LATIN_BOLD = FONT_DIR / "NotoSans-SemiBold.ttf"


def arabic_font_path() -> Path:
    """A font with both Arabic and Latin glyphs: the samples mix the two scripts."""
    candidates = [
        os.environ.get("TTS_COVER_FONT", ""),
        "/usr/share/fonts/truetype/amiri/Amiri-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    raise SystemExit("set TTS_COVER_FONT to an Arabic font that also has Latin glyphs, e.g. Amiri")


def wrap_arabic(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    """Greedy wrap on spaces; each line is measured as it will be drawn (RTL)."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        width = draw.textlength(candidate, font=font, direction="rtl")
        if width <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def waveform(draw: ImageDraw.ImageDraw, wav: Path, box: tuple[int, int, int, int]) -> None:
    audio, _ = sf.read(wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    left, top, right, bottom = box
    columns = 640
    step = max(1, len(audio) // columns)
    mid = (top + bottom) / 2
    half = (bottom - top) / 2
    peak = float(np.abs(audio).max()) or 1.0
    for i in range(columns):
        chunk = audio[i * step : (i + 1) * step]
        if len(chunk) == 0:
            break
        amp = float(np.abs(chunk).max()) / peak
        x = left + i * (right - left) / columns
        draw.line([(x, mid - amp * half), (x, mid + amp * half)], fill=ACCENT, width=2)


def cover(entry: dict, index: int, wav: Path, out: Path) -> None:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)

    head = ImageFont.truetype(str(LATIN_BOLD), 30)
    small = ImageFont.truetype(str(LATIN), 24)
    arabic = ImageFont.truetype(str(arabic_font_path()), 42)

    draw.text((72, 56), "arabic-tts-tiny-voca", font=head, fill=FG)
