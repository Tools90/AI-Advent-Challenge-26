from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import ollama_client
from .config import CONTEXT_SIZES, DEFAULT_MODEL, REPORTS_DIR
from .monitor import Sampler, ollama_ram_mb, gpu_snapshot

BENCH_PATH = REPORTS_DIR / "day26_bench.json"
BENCH_MD = REPORTS_DIR / "day26_bench.md"
CONTEXT_PATH = REPORTS_DIR / "day26_context.json"
CONTEXT_MD = REPORTS_DIR / "day26_context.md"


def _slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model)


def _bench_paths(model: str) -> tuple[Path, Path]:
    base = f"day26_bench_{_slug(model)}"
    return REPORTS_DIR / f"{base}.json", REPORTS_DIR / f"{base}.md"


def _context_paths(model: str) -> tuple[Path, Path]:
    base = f"day26_context_{_slug(model)}"
    return REPORTS_DIR / f"{base}.json", REPORTS_DIR / f"{base}.md"

LONG_TEXT = """
RAG (Retrieval-Augmented Generation) — это подход, при котором языковая модель
получает не только вопрос пользователя, но и несколько фрагментов из внешней базы
знаний. Сначала вопрос преобразуется в эмбеддинг, затем выполняется поиск похожих
чанков, после чего найденный контекст добавляется в промпт. Генератор обязан
опираться на этот контекст и указывать источники. Такой подход снижает риск
галлюцинаций и позволяет отвечать по внутренним документам, которые не были
видны модели во время обучения.

Векторный поиск сравнивает эмбеддинги вопроса и документов. Гибридный поиск
дополнительно использует BM25 и объединяет лексическую и семантическую выдачу.
Реранкер получает top-N кандидатов, оценивает пары «вопрос–фрагмент» cross-encoder
моделью и оставляет top-K наиболее релевантных чанков. Порог отсечения отбрасывает
слабые кандидаты. Query rewrite переписывает неполный вопрос в самостоятельный,
используя историю диалога. Память задачи хранит цель, ограничения и уже уточнённые
факты, чтобы к концу длинного диалога ассистент не терял исходную задачу.

Для локального запуска важны три бюджета: размер модели на диске, оперативная
память и видеопамять. Квантование Q4 уменьшает размер примерно в четыре раза по
сравнению с FP16, но всё равно требует места под веса, KV-cache и вычислительные
буферы. Контекст увеличивает KV-cache: чем больше num_ctx, тем больше памяти нужно
на каждый слой. При нехватке VRAM часть слоёв переносится в CPU, что снижает
скорость генерации. Первый запуск включает чтение файла модели с диска и загрузку
весов в память, поэтому он значительно медленнее последующих. Токены в секунду
зависят от модели, квантования, длины промпта, контекста и того, используется ли
GPU полностью или частично.

Для корректного замера нужно фиксировать: размер файла модели, пиковую RAM,
пиковую VRAM, время холодной и тёплой загрузки, количество входных и выходных
токенов, скорость обработки промпта и скорость генерации. Отдельно проверяется
короткий и длинный промпт при одинаковом лимите выходных токенов, а также граница
контекста, после которой модель начинает заметно тормозить или падать с ошибкой.
""".strip()

PROMPTS = [
    {
        "id": "simple",
        "label": "Простой",
        "complexity": 1,
        "prompt": "Что такое RAG? Ответь двумя-тремя предложениями.",
        "max_tokens": 96,
    },
    {
        "id": "medium",
        "label": "Средний",
        "complexity": 2,
        "prompt": "Объясни разницу между vector, hybrid и rerank-поиском. Приведи короткий пример.",
        "max_tokens": 160,
    },
    {
        "id": "long",
        "label": "Длинный",
        "complexity": 3,
        "prompt": (
            "Прочитай текст и выдели: 1) что такое RAG, 2) чем отличаются vector, "
            "hybrid и rerank, 3) какие три бюджета важны для локального запуска. "
            "Ответь структурированно, не более 6 пунктов.\n\n" + LONG_TEXT
        ),
        "max_tokens": 220,
    },
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _model_size_gb(model: str) -> float | None:
    info = ollama_client.model_info(model)
    if not info:
        return None
    return round(float(info.get("size") or 0) / 1024**3, 2)


def _run_one(
    model: str,
    prompt: str,
    *,
    phase: str,
    prompt_id: str,
    num_ctx: int,
    max_tokens: int,
    log: Callable[[str], None],
) -> dict[str, Any]:
    log(f"{phase}: запуск {prompt_id}, ctx={num_ctx}, max_tokens={max_tokens}")
    sampler = Sampler().start()
    started = time.perf_counter()
    try:
        result = ollama_client.generate(
            model,
            prompt,
            num_ctx=num_ctx,
            max_tokens=max_tokens,
            keep_alive="5m",
        )
    except Exception as exc:
        sampler.stop()
        log(f"ОШИБКА: {exc}")
        return {
            "phase": phase,
            "prompt_id": prompt_id,
            "ctx": num_ctx,
            "error": str(exc),
            "wall_s": round(time.perf_counter() - started, 3),
        }
    peaks = sampler.stop()
    metrics = result["metrics"]
    runtime = result["runtime"]
    row = {
        "phase": phase,
        "prompt_id": prompt_id,
        "ctx": num_ctx,
        "wall_s": round(time.perf_counter() - started, 3),
        **metrics,
        **peaks,
        "processor": runtime.get("processor"),
        "answer": result["text"].strip(),
        "runtime": runtime,
    }
    log(
        f"{phase}: {metrics.get('output_tokens')} токенов, "
        f"{metrics.get('tok_s')} tok/s, RAM {peaks.get('ram_peak_mb')} MB"
    )
    return row


def _summary(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    ok = [row for row in rows if not row.get("error")]
    return {
        "model": model,
        "model_size_gb": _model_size_gb(model),
        "runs": len(rows),
        "errors": len(rows) - len(ok),
        "cold_load_s": next((r.get("load_s") for r in ok if r.get("phase") == "cold"), None),
        "warm_load_s": next((r.get("load_s") for r in ok if r.get("phase") == "warm"), None),
        "best_tok_s": max((r.get("tok_s") or 0 for r in ok), default=None),
        "max_ram_mb": max((r.get("ram_peak_mb") or 0 for r in ok), default=None),
        "max_vram_mb": max((r.get("gpu_peak_mb") or 0 for r in ok), default=None),
        "compact": [
            {
                "phase": r.get("phase"),
                "prompt_id": r.get("prompt_id"),
                "prompt_tokens": r.get("prompt_tokens"),
                "output_tokens": r.get("output_tokens"),
                "tok_s": r.get("tok_s"),
                "load_s": r.get("load_s"),
                "ram_mb": r.get("ram_peak_mb"),
            }
            for r in ok
        ],
    }


def _context_summary(model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [row for row in rows if not row.get("error")]
    if not ok:
        return {
            "model": model,
            "checked": len(rows),
            "errors": len(rows),
            "conclusion": "Все прогоны завершились ошибкой — контекст не работает.",
        }
    best = max(ok, key=lambda row: row.get("tok_s") or 0)
    last = ok[-1]
    max_effective = max(((row.get("runtime") or {}).get("context_length") or 0) for row in ok)
    max_requested = max(int(row.get("ctx") or 0) for row in ok)
    max_ram = max((row.get("ram_peak_mb") or 0) for row in ok)
    max_vram = max((row.get("gpu_peak_mb") or 0) for row in ok)
    capped = any(int(row.get("ctx") or 0) > ((row.get("runtime") or {}).get("context_length") or 0) for row in ok)
    best_tok = best.get("tok_s") or 0
    last_tok = last.get("tok_s") or 0
    ratio = round(best_tok / last_tok, 1) if last_tok else None
    reasons = []
    if capped:
        reasons.append(f"запросы больше {max_effective} ограничены пределом модели {max_effective}")
    if max_vram >= 5500:
        reasons.append(f"VRAM почти впритык: {max_vram:.0f} МБ из ~6144 МБ")
    if ratio and ratio >= 2:
        reasons.append(f"скорость упала с {best_tok:.1f} до {last_tok:.1f} tok/s (в {ratio} раза)")
    if last_tok and last_tok < 2:
        reasons.append(f"скорость {last_tok:.1f} tok/s — практически не работает")
    if not rows or not any(row.get("error") for row in rows):
        reasons.append("ошибок и OOM нет")
    conclusion = "Уперлись: " + "; ".join(reasons) + "." if reasons else "Предел не достигнут."
    return {
        "model": model,
        "checked": len(rows),
        "errors": sum(1 for row in rows if row.get("error")),
        "max_effective": max_effective,
        "max_requested": max_requested,
        "capped": capped,
        "best_ctx": best.get("ctx"),
        "best_tok_s": round(best_tok, 1),
        "last_ctx": last.get("ctx"),
        "last_tok_s": round(last_tok, 1),
        "slowdown": ratio,
        "max_ram_mb": round(max_ram, 1),
        "max_vram_mb": round(max_vram, 1),
        "conclusion": conclusion,
    }


def _write_bench_report(model: str, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"summary": summary, "prompts": PROMPTS, "results": rows}, ensure_ascii=False, indent=2)
    BENCH_PATH.write_text(payload, encoding="utf-8")
    model_path, _ = _bench_paths(model)
    model_path.write_text(payload, encoding="utf-8")
    lines = [
        "# Day 26: локальная LLM — замеры",
        "",
        f"- Модель: **{model}**",
        f"- Размер модели: **{summary.get('model_size_gb', '—')} ГБ**",
        f"- Cold load: **{summary.get('cold_load_s', '—')} с**",
        f"- Warm load: **{summary.get('warm_load_s', '—')} с**",
        f"- Пик RAM: **{summary.get('max_ram_mb', '—')} МБ**",
        f"- Пик VRAM: **{summary.get('max_vram_mb', '—')} МБ**",
        "",
        "| # | Фаза | Запрос | ctx | prompt tok | out tok | load s | prompt s | eval s | tok/s | RAM MB | VRAM MB |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows, 1):
        lines.append(
            f"| {index} | {row.get('phase','—')} | {row.get('prompt_id','—')} | {row.get('ctx','—')} | "
            f"{row.get('prompt_tokens','—')} | {row.get('output_tokens','—')} | {row.get('load_s','—')} | "
            f"{row.get('prompt_eval_s','—')} | {row.get('eval_s','—')} | {row.get('tok_s','—')} | "
            f"{row.get('ram_peak_mb','—')} | {row.get('gpu_peak_mb','—')} |"
        )
    BENCH_MD.write_text("\n".join(lines), encoding="utf-8")
    _, model_md = _bench_paths(model)
    model_md.write_text("\n".join(lines), encoding="utf-8")


def _write_context_report(model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = _context_summary(model, rows)
    payload = json.dumps({"model": model, "summary": summary, "results": rows}, ensure_ascii=False, indent=2)
    CONTEXT_PATH.write_text(payload, encoding="utf-8")
    model_path, _ = _context_paths(model)
    model_path.write_text(payload, encoding="utf-8")
    lines = [
        "# Day 26: граница контекста",
        "",
        f"Модель: **{model}**",
        "",
        "## Вывод",
        "",
        f"**{summary['conclusion']}**",
        "",
        f"- Проверено значений: **{summary['checked']}**",
        f"- Фактический максимум context_length: **{summary['max_effective']}**",
        f"- Лучшая скорость: **{summary['best_tok_s']} tok/s** при ctx={summary['best_ctx']}",
        f"- Последний шаг: ctx={summary['last_ctx']}, **{summary['last_tok_s']} tok/s**",
        f"- Пик RAM: **{summary['max_ram_mb']} МБ**, пик VRAM: **{summary['max_vram_mb']} МБ**",
        f"- Ошибок: **{summary['errors']}**",
        "",
        "| ctx | effective | статус | load s | prompt tok | out tok | tok/s | RAM MB | VRAM MB | ошибка |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        status = "ошибка" if row.get("error") else "ok"
        effective = (row.get("runtime") or {}).get("context_length")
        lines.append(
            f"| {row.get('ctx')} | {effective or '—'} | {status} | {row.get('load_s','—')} | "
            f"{row.get('prompt_tokens','—')} | {row.get('output_tokens','—')} | "
            f"{row.get('tok_s','—')} | {row.get('ram_peak_mb','—')} | "
            f"{row.get('gpu_peak_mb','—')} | {row.get('error','')} |"
        )
    lines.extend(
        [
            "",
            "Примечание: Qwen2.5 3B/7B/14B имеют штатный контекст 32768. "
            "Запросы с num_ctx больше 32768 Ollama принимает, но фактический "
            "context_length остаётся 32768; это предел модели, а не сбой железа.",
        ]
    )
    CONTEXT_MD.write_text("\n".join(lines), encoding="utf-8")
    _, model_md = _context_paths(model)
    model_md.write_text("\n".join(lines), encoding="utf-8")
    return summary


class Job:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.lock = threading.Lock()
        self.state: dict[str, Any] = {
            "kind": kind,
            "running": False,
            "logs": "",
            "error": "",
            "startedAt": None,
            "finishedAt": None,
            "results": [],
            "summary": {},
        }

    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.state["logs"] = (self.state["logs"] + f"[{stamp}] {message}\n")[-12000:]

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state, ensure_ascii=False))

    def start(self, model: str) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.state.update(
                {
                    "running": True,
                    "logs": "",
                    "error": "",
                    "startedAt": _now(),
                    "finishedAt": None,
                    "results": [],
                    "summary": {},
                    "model": model,
                }
            )
        threading.Thread(target=self._run, args=(model,), daemon=True).start()
        return True

    def reset(self) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.state.update(
                {
                    "running": False,
                    "logs": "",
                    "error": "",
                    "startedAt": None,
                    "finishedAt": None,
                    "results": [],
                    "summary": {},
                }
            )
            return True

    def _run(self, model: str) -> None:
        try:
            self.log(f"Модель: {model}")
            if self.kind == "bench":
                rows = self._run_bench(model)
                summary = _summary(rows, model)
                _write_bench_report(model, rows, summary)
                with self.lock:
                    self.state["results"] = rows
                    self.state["summary"] = summary
            else:
                rows = self._run_context(model)
                summary = _write_context_report(model, rows)
                with self.lock:
                    self.state["results"] = rows
                    self.state["summary"] = summary
            self.log("Готово.")
        except Exception as exc:
            self.log(f"Критическая ошибка: {exc}")
            with self.lock:
                self.state["error"] = str(exc)
        finally:
            with self.lock:
                self.state["running"] = False
                self.state["finishedAt"] = _now()

    def _run_bench(self, model: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        self.log("Выгружаю модель для холодного старта.")
        ollama_client.unload_all()
        simple = PROMPTS[0]
        rows.append(
            _run_one(
                model,
                simple["prompt"],
                phase="cold",
                prompt_id=simple["id"],
                num_ctx=4096,
                max_tokens=simple["max_tokens"],
                log=self.log,
            )
        )
        rows.append(
            _run_one(
                model,
                simple["prompt"],
                phase="warm",
                prompt_id=simple["id"],
                num_ctx=4096,
                max_tokens=simple["max_tokens"],
                log=self.log,
            )
        )
        for prompt in PROMPTS[1:]:
            rows.append(
                _run_one(
                    model,
                    prompt["prompt"],
                    phase="warm",
                    prompt_id=prompt["id"],
                    num_ctx=4096,
                    max_tokens=prompt["max_tokens"],
                    log=self.log,
                )
            )
        return rows

    def _run_context(self, model: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ctx in CONTEXT_SIZES:
            ollama_client.unload_all()
            row = _run_one(
                model,
                "Кратко объясни, что такое RAG, и назови три его преимущества.",
                phase="context",
                prompt_id=f"ctx_{ctx}",
                num_ctx=ctx,
                max_tokens=64,
                log=self.log,
            )
            rows.append(row)
            if row.get("error"):
                self.log(f"ctx={ctx}: ошибка, останавливаю прогон.")
                break
        return rows


BENCH_JOB = Job("bench")
CONTEXT_JOB = Job("context")


def prompts() -> list[dict[str, Any]]:
    return PROMPTS


def reset_all() -> bool:
    if BENCH_JOB.state["running"] or CONTEXT_JOB.state["running"]:
        return False
    ollama_client.unload_all()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    for path in REPORTS_DIR.glob("day26_*"):
        if path.is_file():
            path.unlink(missing_ok=True)
    BENCH_JOB.reset()
    CONTEXT_JOB.reset()
    return True


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def last_bench(model: str | None = None) -> dict[str, Any]:
    if model:
        path, _ = _bench_paths(model)
        return _read_json(path)
    return _read_json(BENCH_PATH)


def last_context(model: str | None = None) -> dict[str, Any]:
    if model:
        path, _ = _context_paths(model)
        return _read_json(path)
    return _read_json(CONTEXT_PATH)
