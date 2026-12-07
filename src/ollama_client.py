from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .config import OLLAMA_URL


class OllamaError(RuntimeError):
    pass


def _request(path: str, payload: dict[str, Any] | None = None, timeout: float = 600) -> dict[str, Any]:
    url = f"{OLLAMA_URL}{path}"
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise OllamaError(f"Ollama HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaError(f"Ollama недоступна: {exc}") from exc


def version() -> str:
    return str(_request("/api/version", timeout=10).get("version", ""))


def tags() -> list[dict[str, Any]]:
    models = _request("/api/tags", timeout=15).get("models", [])
    return models if isinstance(models, list) else []


def running_models() -> list[dict[str, Any]]:
    models = _request("/api/ps", timeout=15).get("models", [])
    return models if isinstance(models, list) else []


def model_info(name: str) -> dict[str, Any] | None:
    for model in tags():
        if model.get("name") == name or model.get("model") == name:
            return model
    return None


def runtime_info(name: str) -> dict[str, Any]:
    for model in running_models():
        if model.get("name") == name or model.get("model") == name:
            size = float(model.get("size") or 0)
            vram = float(model.get("size_vram") or 0)
            if not size:
                processor = "unknown"
            elif vram >= size * 0.95:
                processor = "GPU"
            elif vram <= 0:
                processor = "CPU"
            else:
                processor = f"GPU/CPU {round(vram / size * 100)}%"
            return {
                "size": size,
                "size_vram": vram,
                "context_length": model.get("context_length"),
                "expires_at": model.get("expires_at"),
                "processor": processor,
            }
    return {}


def _metrics(result: dict[str, Any]) -> dict[str, Any]:
    def seconds(key: str) -> float | None:
        value = result.get(key)
        return round(float(value) / 1e9, 3) if value else None

    prompt_count = int(result.get("prompt_eval_count") or 0)
    eval_count = int(result.get("eval_count") or 0)
    prompt_seconds = (result.get("prompt_eval_duration") or 0) / 1e9
    eval_seconds = (result.get("eval_duration") or 0) / 1e9
    return {
        "total_s": seconds("total_duration"),
        "load_s": seconds("load_duration"),
        "prompt_eval_s": seconds("prompt_eval_duration"),
        "eval_s": seconds("eval_duration"),
        "prompt_tokens": prompt_count,
        "output_tokens": eval_count,
        "prompt_tok_s": round(prompt_count / prompt_seconds, 1) if prompt_seconds else None,
        "tok_s": round(eval_count / eval_seconds, 1) if eval_seconds else None,
        "done_reason": result.get("done_reason"),
    }


def generate(
    model: str,
    prompt: str,
    *,
    num_ctx: int = 4096,
    temperature: float = 0.7,
    max_tokens: int = 256,
    keep_alive: str | int = "5m",
    timeout: float = 900,
) -> dict[str, Any]:
    result = _request(
        "/api/generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "num_ctx": num_ctx,
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        },
        timeout=timeout,
    )
    return {
        "text": result.get("response", ""),
        "metrics": _metrics(result),
        "runtime": runtime_info(model),
        "raw": result,
    }


def chat(
    model: str,
    messages: list[dict[str, str]],
    *,
    num_ctx: int = 4096,
    temperature: float = 0.7,
    max_tokens: int = 512,
    keep_alive: str | int = "5m",
    timeout: float = 900,
) -> dict[str, Any]:
    result = _request(
        "/api/chat",
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "num_ctx": num_ctx,
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        },
        timeout=timeout,
    )
    message = result.get("message") or {}
    return {
        "text": message.get("content", ""),
        "metrics": _metrics(result),
        "runtime": runtime_info(model),
        "raw": result,
    }


def unload(model: str) -> None:
    try:
        _request(
            "/api/generate",
            {"model": model, "prompt": "", "stream": False, "keep_alive": 0},
            timeout=30,
        )
    except OllamaError:
        pass


def unload_all() -> None:
    for item in running_models():
        name = item.get("name") or item.get("model")
        if name:
            unload(str(name))
