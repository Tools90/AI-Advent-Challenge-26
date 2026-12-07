from __future__ import annotations

import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import bench, ollama_client
from .config import DEFAULT_MODEL, HOST, MODEL_DIR, PORT, REPORTS_DIR, WEB_DIR
from .monitor import Sampler, system_snapshot

ROOT = Path(__file__).resolve().parent.parent
SERVER_STARTED = time.time()
CHAT_LOCK = threading.Lock()


def _job_running() -> bool:
    return bench.BENCH_JOB.state["running"] or bench.CONTEXT_JOB.state["running"]


def _disk_model_info(name: str) -> dict[str, object]:
    model_name, _, tag = name.partition(":")
    tag = tag or "latest"
    namespace = model_name if "/" in model_name else f"library/{model_name}"
    manifest = MODEL_DIR / "manifests" / "registry.ollama.ai" / namespace / tag
    if not manifest.exists():
        return {}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    layers = data.get("layers") or []
    model_layers = [
        layer for layer in layers
        if "image.model" in str(layer.get("mediaType", ""))
    ]
    if not model_layers:
        return {}
    largest = max(model_layers, key=lambda layer: float(layer.get("size") or 0))
    digest = str(largest.get("digest") or "")
    blob = MODEL_DIR / "blobs" / digest.replace(":", "-")
    size = float(largest.get("size") or 0)
    return {
        "disk_path": str(blob),
        "disk_size": int(size),
        "disk_size_gb": round(size / 1024**3, 2),
        "disk_size_mb": round(size / 1024**2, 1),
    }


def _status() -> dict[str, object]:
    ollama: dict[str, object] = {
        "online": False,
        "version": None,
        "error": "",
        "models": [],
        "running": [],
    }
    try:
        ollama["online"] = True
        ollama["version"] = ollama_client.version()
        models = []
        for item in ollama_client.tags():
            name = item.get("name") or item.get("model")
            models.append(
                {
                    "name": name,
                    "size": item.get("size"),
                    "size_gb": round(float(item.get("size") or 0) / 1024**3, 2),
                    "modified": item.get("modified_at"),
                    "family": (item.get("details") or {}).get("family"),
                    "parameters": (item.get("details") or {}).get("parameter_size"),
                    "quantization": (item.get("details") or {}).get("quantization_level"),
                    **_disk_model_info(str(name)),
                }
            )
        ollama["models"] = models
        ollama["running"] = [
            {
                "name": item.get("name") or item.get("model"),
                "size": item.get("size"),
                "size_vram": item.get("size_vram"),
                "context_length": item.get("context_length"),
                "expires_at": item.get("expires_at"),
            }
            for item in ollama_client.running_models()
        ]
    except ollama_client.OllamaError as exc:
        ollama["error"] = str(exc)
    return {
        "ollama": ollama,
        "system": system_snapshot(),
        "model_dir": str(MODEL_DIR),
        "default_model": DEFAULT_MODEL,
        "server_uptime_s": round(time.time() - SERVER_STARTED, 1),
        "jobs": {
            "bench": bench.BENCH_JOB.snapshot(),
            "context": bench.CONTEXT_JOB.snapshot(),
        },
        "prompts": bench.prompts(),
    }


def _chat(payload: dict[str, object]) -> dict[str, object]:
    model = str(payload.get("model") or DEFAULT_MODEL)
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Нужен непустой список messages")
    clean: list[dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        content = str(item.get("content") or "")
        if content.strip():
            clean.append({"role": role, "content": content})
    if not clean:
        raise ValueError("История сообщений пуста")
    num_ctx = int(payload.get("num_ctx") or 4096)
    temperature = float(payload.get("temperature") or 0.7)
    max_tokens = int(payload.get("max_tokens") or 512)
    sampler = Sampler().start()
    started = time.perf_counter()
    try:
        with CHAT_LOCK:
            result = ollama_client.chat(
                model,
                clean,
                num_ctx=num_ctx,
                temperature=temperature,
                max_tokens=max_tokens,
            )
    finally:
        peaks = sampler.stop()
    return {
        "model": model,
        "text": result["text"],
        "metrics": result["metrics"],
        "runtime": result["runtime"],
        "peaks": peaks,
        "wall_s": round(time.perf_counter() - started, 3),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "AIAdvent26/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _json(self, data: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        self._json({"error": message}, status)

    def _read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Некорректный JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("JSON должен быть объектом")
        return value

    def _file(self, path: Path, content_type: str | None = None) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            return
        if path == "/api/status":
            self._json(_status())
            return
        if path == "/api/bench/status":
            self._json(bench.BENCH_JOB.snapshot())
            return
        if path == "/api/context/status":
            self._json(bench.CONTEXT_JOB.snapshot())
            return
        if path == "/api/report":
            model = parse_qs(parsed.query).get("model", [None])[0]
            self._json({"bench": bench.last_bench(model), "context": bench.last_context(model)})
            return
        if path.startswith("/reports/"):
            name = path.removeprefix("/reports/").replace("\\", "/")
            if "/" in name or ".." in name:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._file(REPORTS_DIR / name)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/chat":
                self._json(_chat(self._read_json()))
                return
            if path == "/api/bench/start":
                payload = self._read_json()
                if _job_running():
                    self.send_json_conflict("Дождитесь завершения текущего прогона.")
                    return
                model = str(payload.get("model") or DEFAULT_MODEL)
                started = bench.BENCH_JOB.start(model)
                self._json({"started": started, "status": bench.BENCH_JOB.snapshot()})
                return
            if path == "/api/context/start":
                payload = self._read_json()
                if _job_running():
                    self.send_json_conflict("Дождитесь завершения текущего прогона.")
                    return
                model = str(payload.get("model") or DEFAULT_MODEL)
                started = bench.CONTEXT_JOB.start(model)
                self._json({"started": started, "status": bench.CONTEXT_JOB.snapshot()})
                return
            if path == "/api/reset":
                if not bench.reset_all():
                    self.send_json_conflict("Дождитесь завершения текущего прогона.")
                    return
                self._json({"status": "ok"})
                return
            if path == "/api/unload":
                payload = self._read_json()
                model = str(payload.get("model") or DEFAULT_MODEL)
                ollama_client.unload(model)
                self._json({"status": "ok"})
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._error(str(exc))
        except ollama_client.OllamaError as exc:
            self._error(str(exc), HTTPStatus.BAD_GATEWAY)
        except Exception as exc:
            self._error(f"{type(exc).__name__}: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def send_json_conflict(self, message: str) -> None:
        self._json({"error": message}, HTTPStatus.CONFLICT)


def main() -> None:
    port = PORT
    server = ThreadingHTTPServer((HOST, port), Handler)
    print(f"Day 26 UI: http://{HOST}:{port}")
    print(f"Ollama: {ollama_client.version() if _status()['ollama']['online'] else 'offline'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
