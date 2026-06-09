"""
FastAPI бэкенд pre-MVP «AI-конструктор адаптации стажёров».

Эндпоинты:
  GET  /                   -> фронт (single-page)
  POST /api/generate       -> бриф руководителя -> черновик программы 30/60/90
  POST /api/approve        -> сохранить утверждённую программу
  GET  /api/program        -> вернуть утверждённую программу (или null)
  POST /api/progress       -> обновить состояние чекбокса стажёра
  GET  /api/progress       -> вернуть все чекбоксы
  POST /api/ask            -> вопрос стажёра -> RAG + YandexGPT Lite (с отказом)
  GET  /api/gaps           -> лог вопросов без ответа в базе (для руководителя)
  GET  /api/health         -> статус индекса
"""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .rag import build_index, search, SIMILARITY_THRESHOLD
from .yandex_client import generate_answer, generate_program
from .storage import (
    save_program, get_program,
    set_task, get_progress,
    log_gap, get_gaps,
)

BASE_DIR = Path(__file__).resolve().parent
KB_PATH = BASE_DIR.parent / "data" / "knowledge_base.md"

app = FastAPI(title="Intern Onboarding pre-MVP")

_index_size = 0


@app.on_event("startup")
def _startup():
    global _index_size
    try:
        _index_size = build_index(str(KB_PATH))
        print(f"[OK] FAISS-индекс построен: {_index_size} чанков из базы маркетинга.")
    except Exception as e:
        print(f"[WARN] Индекс не построен (проверьте ключи Yandex): {e}")


# ─── модели запросов ──────────────────────────────────────────────────────────

class Brief(BaseModel):
    role: str = "Стажёр отдела маркетинга"
    level: str = "Junior / без опыта"
    goals: str = ""
    tools: str = ""
    outcome: str = ""


class ApproveRequest(BaseModel):
    program: str


class ProgressUpdate(BaseModel):
    task_key: str
    checked: bool


class Question(BaseModel):
    question: str


# ─── эндпоинты ────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"index_chunks": _index_size, "threshold": SIMILARITY_THRESHOLD}


@app.post("/api/generate")
def api_generate(brief: Brief):
    """Сторона руководителя: генерация черновика программы из брифа."""
    try:
        program_text = generate_program(brief.dict())
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"program": program_text}


@app.post("/api/approve")
def api_approve(req: ApproveRequest):
    """Сохранить утверждённую программу, сбросить прогресс стажёра."""
    if not req.program.strip():
        raise HTTPException(status_code=400, detail="Текст программы пустой.")
    save_program(req.program)
    return {"ok": True}


@app.get("/api/program")
def api_program():
    """Вернуть утверждённую программу (program=null если ещё не утверждалась)."""
    return get_program()


@app.post("/api/progress")
def api_update_progress(req: ProgressUpdate):
    """Сохранить состояние одного чекбокса задачи стажёра."""
    set_task(req.task_key, req.checked)
    return {"ok": True}


@app.get("/api/progress")
def api_get_progress():
    """Вернуть словарь {task_key: bool} всех чекбоксов."""
    return get_progress()


@app.post("/api/ask")
def api_ask(q: Question):
    """Сторона стажёра: source-grounded FAQ с честным отказом."""
    context, sources, score = search(q.question)
    if not context:
        # источника в базе нет -> не зовём LLM, сразу честный отказ
        log_gap(q.question, score)  # фиксируем пробел для руководителя
        return {
            "answer": "В материалах нет точного ответа, уточните у руководителя.",
            "sources": [],
            "grounded": False,
            "max_score": round(score, 3),
        }
    answer = generate_answer(q.question, context)
    return {
        "answer": answer,
        "sources": sources,
        "grounded": True,
        "max_score": round(score, 3),
    }


@app.get("/api/gaps")
def api_gaps():
    """Лог вопросов, на которые FAQ не нашёл ответа. Для руководителя."""
    return get_gaps()


# ─── фронт ───────────────────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/")
def root():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))
