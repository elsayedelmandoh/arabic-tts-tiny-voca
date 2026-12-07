"""Regenerate docs/results/*.wav and docs/results/manifest.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "results"
sys.path.insert(0, str(ROOT / "src"))

import soundfile as sf  # noqa: E402

from tiny_voca_tts import TinyVocaONNX  # noqa: E402

MSA = "مرحبا بكم في نشرة الأخبار. يشهد الطقس اليوم ارتفاعا في درجات الحرارة، مع رياح خفيفة في المساء."
MIXED = "اجتماع الـ team سيكون غدا الساعة العاشرة على Zoom، فلا تنس مراجعة الـ slides قبل الـ meeting."
EGYPTIAN = "إزيك يا صاحبي، أنا رايح الشغل دلوقتي وهكلمك أول ما أوصل إن شاء الله."

SAMPLES = [
    ("01_msa_male.wav", MSA, "arcs_male", "Plain MSA, no English. Both sentences are from the model's own samples/texts.txt."),
    ("02_code_switch_male.wav", MIXED, "arcs_male", "MSA with English technical words in the same sentence (Zoom, slides, meeting)."),
    ("03_egyptian_male.wav", EGYPTIAN, "arcs_male", "Egyptian dialect, written as it is spoken. The model reads it with MSA rules, so the vowels and stress are not Egyptian."),
    ("04_code_switch_female.wav", MIXED, "arcs_female", "Same sentence as 02 in the second voice."),
    ("05_msa_female.wav", MSA, "arcs_female", "Same sentence as 01 in the second voice."),
    ("06_egyptian_female.wav", EGYPTIAN, "arcs_female", "Same sentence as 03 in the second voice."),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    engine = TinyVocaONNX()
    engine.synthesize("جملة قصيرة للتسخين.", voice="arcs_male")   # load CATT once, so the numbers below are warm
    manifest = []
    for name, text, voice, note in SAMPLES:
        result = engine.synthesize(text, voice=voice)
        path = OUT / name
        sf.write(path, result.audio, result.sample_rate, subtype="PCM_16")
        entry = {
            "file": f"docs/results/{name}",
            "voice": voice,
            "text": text,
            "note": note,
            **{k: v for k, v in result.as_dict().items() if k != "sample_rate"},
        }
        manifest.append(entry)
        print(f"{name:28} {entry['audio_seconds']:>6.2f}s audio  {entry['total_seconds']:>5.2f}s work  {entry['realtime_factor']:>5.1f}x")
    (OUT / "manifest.json").write_text(
        json.dumps({"model": "oddadmix/tiny-voca-arabic-code-switching", "samples": manifest},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
