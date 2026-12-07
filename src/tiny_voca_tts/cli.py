"""Command line: text in, WAV out."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import NothingToPronounce, TinyVocaONNX


def build_parser() -> argparse.ArgumentParser:
    """The argument parser, on its own so the tests can check it without a model."""
    parser = argparse.ArgumentParser(
        prog="tiny-voca-tts",
        description="Arabic/English code-switching TTS on the CPU (ONNX).",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="text to read")
    source.add_argument("--text-file", type=Path, help="read the text from a UTF-8 file")
    parser.add_argument("--out", type=Path, required=True, help="output .wav")
    parser.add_argument("--voice", default="arcs_male", help="arcs_male or arcs_female")
    parser.add_argument("--speed", type=float, default=1.0, help="1.0 is normal")
    parser.add_argument("--pitch-shift", type=float, default=0.0, help="added to log F0, 0.058 is about a semitone")
    parser.add_argument("--pitch-range", type=float, default=1.0, help="scale pitch movement, 1 is as predicted")
    parser.add_argument("--threads", type=int, default=1, help="ONNX Runtime CPU threads")
    parser.add_argument("--model-dir", type=Path, default=None, help="where the model files live (downloaded if missing)")
    parser.add_argument("--json", action="store_true", help="print timings as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    engine = TinyVocaONNX(args.model_dir, threads=args.threads)
    try:
        result = engine.synthesize(text, voice=args.voice, speed=args.speed,
                                   pitch_shift=args.pitch_shift, pitch_range=args.pitch_range)
    except NothingToPronounce as error:
        parser.exit(2, f"{error}. Nothing was written.\n")

    import soundfile as sf

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, result.audio, result.sample_rate, subtype="PCM_16")

    stats = result.as_dict()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        print(f"wrote {args.out} ({stats['audio_seconds']}s of audio in {stats['total_seconds']}s, "
              f"{stats['realtime_factor']}x real time, first audio after {stats['first_audio_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
