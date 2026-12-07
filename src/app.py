"""A small web page: type Arabic, get audio. Standard library only.

    python src/app.py             # http://127.0.0.1:8000
    python src/app.py --port 8080 --threads 1

One process, one ONNX session, one request at a time (the model is small and
fast; a queue keeps the CPU measurement honest).
"""

from __future__ import annotations

import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tiny_voca_tts import TinyVocaONNX
from tiny_voca_tts.engine import NothingToPronounce

HERE = Path(__file__).resolve().parent
DEMO_TEXT = "اجتماع الـ team سيكون غدا الساعة العاشرة على Zoom، فلا تنس مراجعة الـ slides قبل الـ meeting."


class Handler(BaseHTTPRequestHandler):
    engine: TinyVocaONNX
    lock = threading.Lock()
    server_version = "tiny-voca-tts"

    def log_message(self, fmt: str, *args) -> None:   # quiet, one line per request
        print(f"{self.address_string()} {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = (HERE / "web" / "index.html").read_text(encoding="utf-8")
            self._send(200, page.replace("{{DEMO_TEXT}}", DEMO_TEXT).encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/info":
            info = {
                "voices": self.engine.voices,
                "sample_rate": self.engine.sample_rate,
                "threads": self.engine.threads,
                "model": "oddadmix/tiny-voca-arabic-code-switching",
                "license": "Apache-2.0",
                "demo_text": DEMO_TEXT,
            }
            self._send(200, json.dumps(info, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/tts":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, b'{"error":"bad json"}', "application/json; charset=utf-8")
            return

        text = str(payload.get("text") or "").strip()
        voice = payload.get("voice") or self.engine.voices[0]
        try:
            speed = float(payload.get("speed") or 1.0)
        except (TypeError, ValueError):
            speed = 1.0
        if not text:
            self._send(400, b'{"error":"text is empty"}', "application/json; charset=utf-8")
            return
        if len(text) > 2000:
            self._send(413, b'{"error":"text is longer than 2000 characters"}', "application/json; charset=utf-8")
            return

        try:
            with self.lock:
                result = self.engine.synthesize(text, voice=voice, speed=max(0.5, min(2.0, speed)))
        except NothingToPronounce as error:
            self._send(422, json.dumps({"error": str(error)}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return

        import soundfile as sf

        buffer = io.BytesIO()
        sf.write(buffer, result.audio, result.sample_rate, format="WAV", subtype="PCM_16")
        audio = buffer.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(audio)))
        self.send_header("X-TTS-Stats", json.dumps(result.as_dict()))
        self.send_header("Access-Control-Expose-Headers", "X-TTS-Stats")
        self.end_headers()
        self.wfile.write(audio)


def main() -> None:
    parser = argparse.ArgumentParser(description="web page for tiny-voca Arabic TTS")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args()

    print("loading the model...")
    Handler.engine = TinyVocaONNX(args.model_dir, threads=args.threads)
    print(f"ready: {len(Handler.engine.voices)} voices, {Handler.engine.sample_rate} Hz, "
          f"model loaded in {Handler.engine.load_seconds:.2f}s")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"open http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
