"""The ONNX session wiring, with a stub in place of the 23 MB graph.

Nothing here downloads a model or runs real inference: the stub session records
what the engine asks it for and answers with a fixed block of samples, so the
test can check the contract around the graph (input names, dtypes, the voice
index, chunking, clipping) without pretending to measure the model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tiny_voca_tts import engine

META = {
    "sample_rate": 24000,
    "hop": 240,
    "voices": ["arcs_male", "arcs_female"],
    "max_tokens": 512,
    "max_frames": 3000,
}


class Phonemized:
    """What the model's front end returns: ids, stress and a length."""

    def __init__(self, text: str):
        count = max(1, len(text.split()))
        self.ids = list(range(1, count + 1))
        self.stress = [0] * count

    def __len__(self) -> int:
        return len(self.ids)


class NothingToPronounce(ValueError):
    pass


class Text:
    NothingToPronounce = NothingToPronounce

    def phonemize(self, text: str) -> Phonemized:
        if not any(char.isalnum() for char in text):
            raise NothingToPronounce(text)
        return Phonemized(text)


class StubSession:
    """Stands in for ort.InferenceSession: records the call, returns fixed audio."""

    created: list["StubSession"] = []
    frames_per_token = 10
    loudness = 0.5

    def __init__(self, path, sess_options=None, providers=None):
        self.path = str(path)
        self.sess_options = sess_options
        self.providers = providers
        self.feeds: dict[str, np.ndarray] = {}
        self.runs = 0
        StubSession.created.append(self)

    def run(self, output_names, feeds):
        self.feeds = feeds
        self.runs += 1
        tokens = feeds["tokens"][0]
        frames = max(1, len(tokens) * self.frames_per_token)
        samples = frames * META["hop"]
        audio = np.full((1, samples), self.loudness, dtype=np.float32)
        durations = np.array([frames], dtype=np.float32)
        return audio, durations


def build(monkeypatch, tmp_path, meta=None) -> engine.TinyVocaONNX:
    """A TinyVocaONNX wired to the stub session and a model dir with only model.json."""
    meta = dict(META if meta is None else meta)
    model_dir = Path(tmp_path)
    (model_dir / "onnx").mkdir(parents=True, exist_ok=True)
    (model_dir / "onnx" / "model.json").write_text(json.dumps(meta), encoding="utf-8")
    (model_dir / "onnx" / "model.onnx").write_bytes(b"stub, never read")

    StubSession.created = []
    monkeypatch.setattr(engine.assets, "ensure", lambda model_dir=None, quiet=True: Path(model_dir))
    monkeypatch.setattr(engine.frontend, "setup", lambda model_dir: None)
    monkeypatch.setattr(engine.frontend, "text_module", lambda: Text())
    monkeypatch.setattr(engine.ort, "InferenceSession", StubSession)
    return engine.TinyVocaONNX(model_dir, threads=2)


def test_session_opens_the_graph_with_the_cpu_provider(monkeypatch, tmp_path):
    build(monkeypatch, tmp_path)
    (session,) = StubSession.created
    assert session.path.endswith(str(Path("onnx") / "model.onnx"))
    assert session.providers == ["CPUExecutionProvider"]
    assert session.sess_options.intra_op_num_threads == 2
    assert session.sess_options.inter_op_num_threads == 2


def test_meta_comes_from_model_json(monkeypatch, tmp_path):
    model = build(monkeypatch, tmp_path)
    assert model.sample_rate == 24000
    assert model.voices == ["arcs_male", "arcs_female"]
    assert model.max_tokens == 512
    assert model.max_frames == 3000


def test_the_graph_is_fed_the_names_and_types_it_declares(monkeypatch, tmp_path):
    model = build(monkeypatch, tmp_path)
    model.synthesize("مرحبا بكم", voice="arcs_female", speed=1.1, pitch_shift=0.058, pitch_range=1.2)
    feeds = StubSession.created[0].feeds
    assert set(feeds) == {"tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"}
    assert feeds["tokens"].dtype == np.int64 and feeds["tokens"].shape == (1, 2)
    assert feeds["stress"].dtype == np.int64 and feeds["stress"].shape == (1, 2)
    assert feeds["voice"].tolist() == [1]  # arcs_female is index 1
    assert feeds["speed"].dtype == np.float32 and feeds["speed"][0] == pytest.approx(1.1)
    assert feeds["pitch_shift"][0] == pytest.approx(0.058)
    assert feeds["pitch_range"][0] == pytest.approx(1.2)


def test_each_sentence_is_one_model_call_and_the_audio_is_joined(monkeypatch, tmp_path):
    model = build(monkeypatch, tmp_path)
    result = model.synthesize("أهلا بك. كيف حالك؟")
    session = StubSession.created[0]
    assert session.runs == 2
    assert [utterance.text for utterance in result.utterances] == ["أهلا بك.", "كيف حالك؟"]
    assert len(result.audio) == sum(int(utterance.frames) * META["hop"] for utterance in result.utterances)
    assert result.sample_rate == 24000
    assert result.audio.dtype == np.float32


def test_loud_audio_is_scaled_under_the_peak(monkeypatch, tmp_path):
    StubSession.loudness = 2.0
    try:
        model = build(monkeypatch, tmp_path)
        result = model.synthesize("مرحبا بكم")
        assert float(np.abs(result.audio).max()) == pytest.approx(engine.PEAK, abs=1e-6)
    finally:
        StubSession.loudness = 0.5


def test_an_unknown_voice_is_refused_before_the_graph_runs(monkeypatch, tmp_path):
    model = build(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="voice must be one of"):
        model.synthesize("مرحبا بكم", voice="arcs_child")
    assert StubSession.created[0].runs == 0


def test_a_piece_over_the_frame_budget_is_chunked(monkeypatch, tmp_path):
    """When the graph would overflow max_frames, the engine splits and retries."""
    tight = dict(META, max_frames=25)  # 3 tokens x 10 frames is already over
    model = build(monkeypatch, tmp_path, meta=tight)
    result = model.synthesize("one two three four")
    assert len(result.utterances) >= 2
    assert " ".join(utterance.text for utterance in result.utterances) == "one two three four."
    assert all(utterance.frames <= 25 for utterance in result.utterances)


def test_text_with_nothing_to_pronounce_raises(monkeypatch, tmp_path):
    model = build(monkeypatch, tmp_path)
    with pytest.raises(engine.NothingToPronounce, match=engine.ENGLISH_ONLY):
        model.synthesize("!!! ...")
    assert StubSession.created[0].runs == 0


def test_empty_text_is_refused(monkeypatch, tmp_path):
    model = build(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="text must not be empty"):
        model.synthesize("   ")
