"""A small, CPU-only Arabic/English code-switching TTS wrapper.

Wraps oddadmix/tiny-voca-arabic-code-switching (Apache-2.0) and runs it
through ONNX Runtime. No PyTorch, no GPU, no network at speech time.
"""

from .engine import TinyVocaONNX, Synthesis

__all__ = ["TinyVocaONNX", "Synthesis"]
__version__ = "0.1.0"
