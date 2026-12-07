"""Text to speech with the ONNX graph of tiny-voca-arabic-code-switching.

The speech model is one ONNX graph (phoneme ids in, 24 kHz audio out). Text of
any length is read sentence by sentence and the audio is joined, the same way
the reference ``speak_text`` does it. Nothing here imports PyTorch.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import assets, frontend

PEAK = 0.99
ENGLISH_ONLY = "only symbols, emoji or characters this voice cannot read were found"

_SPACE = re.compile("[\\s\uFEFF]+")
_SENTENCE_END = re.compile(r"""(?:(?<=[.!?؟…])|(?<=[.!?؟…]["')\]»]))\s+(?=\S)""")
_NOT_AN_END = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE | re.ASCII,
)
_NOT_AN_END_ARABIC = re.compile(r"(?:^|[\s(])(?:[\u0621-\u064A]\.)+$")
_CLAUSE_END = re.compile(r"(?<=[,;:—،؛])\s+")
_TEXT_END = re.compile("[\\s\uFEFF]+$")
_CLOSING = "\"'”’)]»"
# A text that already ends in one of these needs no full stop added.
_TERMINAL = ".!?…,;:؟،؛"


class NothingToPronounce(ValueError):
    """No part of the text could be read."""


class UtteranceTooLong(ValueError):
    """One piece is longer than the model's frame budget."""


def sentences(text: str) -> list[str]:
    parts: list[str] = []
    current = ""
    for piece in _SENTENCE_END.split(_SPACE.sub(" ", text).strip()):
        current = f"{current} {piece}" if current else piece
        if not _NOT_AN_END.search(current) and not _NOT_AN_END_ARABIC.search(current):
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return [part for part in parts if any(char.isalnum() for char in part)]


def finished(text: str) -> str:
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    last = _SPACE.split(body)[-1]
    if any(char.isalnum() for char in last):
        marked = last.rstrip(_CLOSING)[-1:] in tuple(_TERMINAL)
    else:
        marked = any(char in ".!?…؟" for char in last) or last in tuple("،؛,;:")
    return text if marked else body + "."


def shorter(text: str) -> list[str]:
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


@dataclass
class Utterance:
    text: str
    phonemes: int
    frames: int
    audio_seconds: float
    phonemize_seconds: float
    model_seconds: float


@dataclass
class Synthesis:
    audio: np.ndarray            # float32 mono, |x| <= PEAK
    sample_rate: int
    utterances: list[Utterance] = field(default_factory=list)
    load_seconds: float = 0.0
    phonemize_seconds: float = 0.0
    model_seconds: float = 0.0
    first_audio_seconds: float = 0.0   # wall time from call start to the first finished chunk
    total_seconds: float = 0.0

    @property
    def audio_seconds(self) -> float:
        return len(self.audio) / self.sample_rate

    @property
    def realtime_factor(self) -> float:
        return self.audio_seconds / self.total_seconds if self.total_seconds else 0.0

    def as_dict(self) -> dict:
        return {
            "audio_seconds": round(self.audio_seconds, 3),
            "sample_rate": self.sample_rate,
            "utterances": len(self.utterances),
            "load_seconds": round(self.load_seconds, 4),
            "phonemize_seconds": round(self.phonemize_seconds, 4),
            "model_seconds": round(self.model_seconds, 4),
            "first_audio_seconds": round(self.first_audio_seconds, 4),
            "total_seconds": round(self.total_seconds, 4),
            "realtime_factor": round(self.realtime_factor, 2),
        }


class TinyVocaONNX:
    """The speech model, ready to speak."""

    def __init__(self, model_dir: str | os.PathLike | None = None, threads: int = 1, quiet: bool = True):
        started = time.perf_counter()
        self.model_dir = assets.ensure(model_dir, quiet=quiet)
        frontend.setup(self.model_dir)
        self.text = frontend.text_module()

        meta = json.loads((self.model_dir / "onnx" / "model.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.sample_rate = int(meta["sample_rate"])
        self.hop = int(meta["hop"])
        self.voices = list(meta["voices"])
        self.max_tokens = int(meta["max_tokens"])
        self.max_frames = int(meta["max_frames"])
        self.threads = threads

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_dir / "onnx" / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        # Build the CATT diacritizer sessions now, quietly (it prints a banner),
        # so the first sentence a user types does not pay for them.
        with contextlib.redirect_stdout(io.StringIO()):
            self.text.phonemize("بسم الله")
        self.load_seconds = time.perf_counter() - started

    # -- one model call -------------------------------------------------
    def _voice(self, phonemized, voice: str, speed: float, pitch_shift: float, pitch_range: float):
        if voice not in self.voices:
            raise ValueError(f"voice must be one of {self.voices}")
        started = time.perf_counter()
        audio, durations = self.session.run(None, {
            "tokens": np.array([phonemized.ids], dtype=np.int64),
            "stress": np.array([phonemized.stress], dtype=np.int64),
            "voice": np.array([self.voices.index(voice)], dtype=np.int64),
            "speed": np.array([speed], np.float32),
            "pitch_shift": np.array([pitch_shift], np.float32),
            "pitch_range": np.array([pitch_range], np.float32),
        })
        frames = float(np.sum(durations))
        if frames > self.max_frames + 1:
            raise UtteranceTooLong(f"{frames:.0f} frames is over the model's {self.max_frames}")
        wave = np.asarray(audio[0], dtype=np.float32)
        if not np.isfinite(wave).all():
            raise RuntimeError("model produced non-finite audio")
        return wave, frames, time.perf_counter() - started

    # -- text of any length ---------------------------------------------
    def synthesize(self, text: str, voice: str = "arcs_male", speed: float = 1.0,
                   pitch_shift: float = 0.0, pitch_range: float = 1.0) -> Synthesis:
        if not text or not text.strip():
            raise ValueError("text must not be empty")
        started = time.perf_counter()
        first_audio = 0.0
        waves: list[np.ndarray] = []
        utterances: list[Utterance] = []
        phonemize_total = 0.0
        model_total = 0.0
        limit = self.max_tokens - 12

        def read(piece: str) -> None:
            nonlocal first_audio, phonemize_total, model_total
            t0 = time.perf_counter()
            try:
                phonemized = self.text.phonemize(piece)
            except self.text.NothingToPronounce:
                return
            t1 = time.perf_counter()
            phonemize_total += t1 - t0
            if len(phonemized) > limit:
                for part in shorter(piece):
                    read(part)
                return
            try:
                wave, frames, spent = self._voice(phonemized, voice, speed, pitch_shift, pitch_range)
            except UtteranceTooLong:
                for part in shorter(piece):
                    read(part)
                return
            model_total += spent
            waves.append(wave)
            utterances.append(Utterance(
                text=piece, phonemes=len(phonemized), frames=int(frames),
                audio_seconds=len(wave) / self.sample_rate,
                phonemize_seconds=round(t1 - t0, 4), model_seconds=round(spent, 4),
            ))
            if not first_audio:
                first_audio = time.perf_counter() - started

        for sentence in sentences(finished(text)):
            read(sentence)
        if not waves:
            raise NothingToPronounce(ENGLISH_ONLY)

        audio = np.concatenate(waves)
        loudest = float(np.abs(audio).max()) if audio.size else 0.0
        if loudest > PEAK:
            audio = audio * (PEAK / loudest)
        return Synthesis(
            audio=audio, sample_rate=self.sample_rate, utterances=utterances,
            load_seconds=0.0, phonemize_seconds=phonemize_total, model_seconds=model_total,
            first_audio_seconds=first_audio, total_seconds=time.perf_counter() - started,
        )
