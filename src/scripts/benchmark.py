"""Honest speed numbers on this machine.

    python src/scripts/benchmark.py          # writes benchmarks/results.json
    python src/scripts/benchmark.py --repeat 5

Three numbers per text, all medians over ``--repeat`` runs:

* **fresh** - the diacritizer cache is cleared first, so the call pays the full
  front-end cost. This is what a new sentence costs in real use.
* **repeat** - the same sentence again with the cache warm. This is what the
  model graph alone is worth once the text has been read once.
* **model** - the ONNX graph alone, taken from the same runs.

The real-time factor is audio seconds produced per second of work.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tiny_voca_tts import TinyVocaONNX  # noqa: E402

TEXTS = {
    "msa": "مرحبا بكم في نشرة الأخبار. يشهد الطقس اليوم ارتفاعا في درجات الحرارة، مع رياح خفيفة في المساء.",
    "code-switching": "اجتماع الـ team سيكون غدا الساعة العاشرة على Zoom، فلا تنس مراجعة الـ slides قبل الـ meeting.",
    "support-reply": "أهلا بك! تم تأكيد الـ order الخاص بك، وستصلك رسالة على WhatsApp فيها الـ tracking number.",
    "egyptian": "إزيك يا صاحبي، أنا رايح الشغل دلوقتي وهكلمك أول ما أوصل إن شاء الله.",
    "paragraph": (
        "قمنا بتدريب الـ model على GPU واحد، والنتائج على الـ validation set كانت ممتازة. "
        "الـ dataset فيه 133 ساعة بعد مراجعة الـ alignment، وحوالي 80% من النصوص فيها كلمات إنجليزي. "
        "الموديل بيشتغل على CPU من غير إنترنت، وده اللي بيخليه مناسب لتطبيق صغير. "
        "لو الكلمة مش واضحة، جرّب تضيف التشكيل بنفسك."
    ),
}


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def cores() -> int:
    try:
        return len([c for c in Path("/proc/cpuinfo").read_text().split("\n\n") if c.strip()])
    except OSError:
        return 0


def clear_diacritizer_cache(engine) -> None:
    """Forget every diacritized phrase, so the next call does the real work."""
    engine.text._diacritized.__globals__["_cache"] = None


def median(values):
    return statistics.median(values)


def measure(engine, text: str, voice: str, repeat: int) -> dict:
    fresh, warm = [], []
    for index in range(repeat):
        clear_diacritizer_cache(engine)
        fresh.append(engine.synthesize(text, voice=voice))
        warm.append(engine.synthesize(text, voice=voice))

    def row(result):
        return {
            "total": result.total_seconds,
            "model": result.model_seconds,
            "phonemize": result.phonemize_seconds,
            "first_audio": result.first_audio_seconds,
            "audio": result.audio_seconds,
        }

    fresh_rows = [row(r) for r in fresh]
    warm_rows = [row(r) for r in warm]
    audio = median(r["audio"] for r in fresh_rows)
    fresh_total = median(r["total"] for r in fresh_rows)
    warm_total = median(r["total"] for r in warm_rows)
    model = median(r["model"] for r in warm_rows)
    return {
        "chars": len(text),
        "phonemes": int(median(sum(u.phonemes for u in r.utterances) for r in fresh)),
        "audio_seconds": round(audio, 3),
        "fresh_seconds": round(fresh_total, 3),
        "fresh_realtime_factor": round(audio / fresh_total, 1),
        "fresh_first_audio_seconds": round(median(r["first_audio"] for r in fresh_rows), 3),
        "fresh_phonemize_seconds": round(median(r["phonemize"] for r in fresh_rows), 3),
        "warm_seconds": round(warm_total, 3),
        "warm_realtime_factor": round(audio / warm_total, 1),
        "warm_first_audio_seconds": round(median(r["first_audio"] for r in warm_rows), 3),
        "model_seconds": round(model, 3),
        "model_only_realtime_factor": round(audio / model, 1),
        "runs": repeat,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--voice", default="arcs_male")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results.json"))
    args = parser.parse_args()

    import onnxruntime as ort

    started = time.perf_counter()
    engine = TinyVocaONNX(args.model_dir, threads=args.threads)
    load = time.perf_counter() - started

    # load already built the CATT sessions; this warms the ONNX graph itself
    engine.synthesize("جملة قصيرة للتسخين.", voice=args.voice)

    rows = {name: measure(engine, text, args.voice, args.repeat) for name, text in TEXTS.items()}
    payload = {
        "cpu": cpu_name(),
        "cores": cores(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "threads": args.threads,
        "voice": args.voice,
        "load_seconds": round(load, 3),
        "sample_rate": engine.sample_rate,
        "model": "oddadmix/tiny-voca-arabic-code-switching",
        "results": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"CPU: {payload['cpu']} ({payload['cores']} core(s) visible, {args.threads} thread used)")
    print(f"onnxruntime {ort.__version__}, python {payload['python']}, "
          f"model + front end loaded in {load:.2f}s\n")
    head = f"{'text':15}{'chars':>6}{'audio s':>8}{'fresh s':>8}{'fresh RTF':>10}{'warm s':>7}{'warm RTF':>9}{'model s':>8}{'model RTF':>10}"
    print(head)
    for name, row in rows.items():
        print(f"{name:15}{row['chars']:>6}{row['audio_seconds']:>8.2f}{row['fresh_seconds']:>8.2f}"
              f"{row['fresh_realtime_factor']:>10.1f}{row['warm_seconds']:>7.2f}"
              f"{row['warm_realtime_factor']:>9.1f}{row['model_seconds']:>8.3f}{row['model_only_realtime_factor']:>10.1f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
