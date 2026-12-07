"""Argument parsing and the wiring from the command line to the engine.

The engine is replaced by a stub and soundfile by a stub writer, so this runs
with nothing downloaded and writes no real audio.
"""
from __future__ import annotations

import sys
import types

import pytest

from tiny_voca_tts import cli


def test_defaults_match_the_documented_ones():
    args = cli.build_parser().parse_args(["--text", "مرحبا", "--out", "a.wav"])
    assert args.voice == "arcs_male"
    assert args.speed == 1.0
    assert args.pitch_shift == 0.0
    assert args.pitch_range == 1.0
    assert args.threads == 1
    assert args.model_dir is None
    assert args.json is False


def test_text_or_text_file_is_required():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--out", "a.wav"])


def test_text_and_text_file_cannot_be_given_together():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--text", "x", "--text-file", "f.txt", "--out", "a.wav"])


def test_out_is_required():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--text", "x"])


def test_the_pitch_flags_parse_as_floats():
    args = cli.build_parser().parse_args(
        ["--text", "x", "--out", "a.wav", "--pitch-shift", "0.058", "--pitch-range", "1.4"]
    )
    assert args.pitch_shift == pytest.approx(0.058)
    assert args.pitch_range == pytest.approx(1.4)


class StubResult:
    audio = [0.0, 0.1, -0.1]
    sample_rate = 24000

    def as_dict(self):
        return {
            "audio_seconds": 0.001,
            "sample_rate": 24000,
            "utterances": 1,
            "load_seconds": 0.0,
            "phonemize_seconds": 0.0,
            "model_seconds": 0.0,
            "first_audio_seconds": 0.0,
            "total_seconds": 0.001,
            "realtime_factor": 1.0,
        }


def test_main_hands_every_flag_to_the_engine(monkeypatch, tmp_path, capsys):
    seen = {}

    class StubEngine:
        def __init__(self, model_dir=None, threads=1):
            seen["model_dir"] = model_dir
            seen["threads"] = threads

        def synthesize(self, text, **kwargs):
            seen["text"] = text
            seen["kwargs"] = kwargs
            return StubResult()

    written = {}

    def write(path, audio, rate, subtype=None):
        written.update(path=path, audio=audio, rate=rate, subtype=subtype)

    monkeypatch.setattr(cli, "TinyVocaONNX", StubEngine)
    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(write=write))

    source = tmp_path / "script.txt"
    source.write_text("اجتماع الـ team غدا.", encoding="utf-8")
    out = tmp_path / "out.wav"

    code = cli.main([
        "--text-file", str(source), "--out", str(out), "--voice", "arcs_female",
        "--speed", "1.1", "--pitch-shift", "0.058", "--pitch-range", "1.2",
        "--threads", "2", "--json",
    ])

    assert code == 0
    assert seen["text"] == "اجتماع الـ team غدا."
    assert seen["threads"] == 2
    assert seen["kwargs"] == {
        "voice": "arcs_female",
        "speed": 1.1,
        "pitch_shift": 0.058,
        "pitch_range": 1.2,
    }
    assert written["path"] == out
    assert written["rate"] == 24000
    assert written["subtype"] == "PCM_16"
    assert '"sample_rate": 24000' in capsys.readouterr().out


def test_nothing_to_pronounce_exits_with_status_two(monkeypatch, tmp_path):
    from tiny_voca_tts.engine import NothingToPronounce

    class StubEngine:
        def __init__(self, model_dir=None, threads=1):
            pass

        def synthesize(self, text, **kwargs):
            raise NothingToPronounce("only symbols were found")

    monkeypatch.setattr(cli, "TinyVocaONNX", StubEngine)
    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(write=lambda *a, **k: None))

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--text", "!!!", "--out", str(tmp_path / "out.wav")])
    assert exit_info.value.code == 2
    assert not (tmp_path / "out.wav").exists()
