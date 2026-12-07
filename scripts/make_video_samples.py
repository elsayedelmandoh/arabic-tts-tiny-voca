"""Render samples/*.wav as samples/*.mp4 with a still cover, for the README."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
NOTO = Path("/usr/share/fonts/truetype/noto")
FONT = Path(os.environ.get("TTS_COVER_FONT", "/usr/share/fonts/truetype/amiri/Amiri-Regular.ttf"))
W, H = 1280, 720
BG, FG, DIM, ACCENT = (15, 23, 32), (242, 245, 247), (124, 139, 154), (77, 163, 255)

def wrap(draw, text, font, max_width):
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font, direction="rtl") <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    return lines + [current] if current else lines

def waveform(draw, wav, box):
    a, _ = sf.read(wav, dtype="float32")
    a = a.mean(axis=1) if a.ndim > 1 else a
    l, t, r, b = box
    m, h, p = (t + b) / 2, (b - t) / 2, float(np.abs(a).max()) or 1.0
    s = max(1, len(a) // 640)
    for i in range(640):
        c = a[i * s:(i + 1) * s]
        if len(c) == 0:
            break
        y = float(np.abs(c).max()) / p * h
        x = l + i * (r - l) / 640
        draw.line([(x, m - y), (x, m + y)], fill=ACCENT, width=2)

def cover(entry, index, wav, out):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    head = ImageFont.truetype(str(NOTO / "NotoSans-SemiBold.ttf"), 30)
    small = ImageFont.truetype(str(NOTO / "NotoSans-Regular.ttf"), 24)
    arabic = ImageFont.truetype(str(FONT), 42)
    draw.text((72, 56), "arabic-tts-tiny-voca", font=head, fill=FG)
    draw.text((72, 100), f"sample {index:02d}  ·  {entry['voice']}  ·  {entry['audio_seconds']:.1f} s",
              font=small, fill=DIM)
    lines = wrap(draw, entry["text"], arabic, W - 200)
    y = int(330 - len(lines) * 36)
    for line in lines:
        draw.text((W - 72, y), line, font=arabic, fill=FG, anchor="ra", direction="rtl")
        y += 72
    waveform(draw, wav, (72, 470, W - 72, 600))
    draw.text((72, 640), "oddadmix/tiny-voca-arabic-code-switching  ·  ONNX Runtime  ·  24 kHz",
              font=small, fill=DIM)
    image.save(out)

def main():
    manifest = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        for index, entry in enumerate(manifest["samples"], start=1):
            wav = ROOT / entry["file"]
            png = Path(tmp) / f"{index:02d}.png"
            cover(entry, index, wav, png)
            out = wav.with_suffix(".mp4")
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "2",
                "-i", str(png), "-i", str(wav), "-c:v", "libx264", "-preset", "veryslow",
                "-crf", "30", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-b:a", "128k", "-movflags", "+faststart", "-shortest", str(out),
            ], check=True)

if __name__ == "__main__":
    main()
