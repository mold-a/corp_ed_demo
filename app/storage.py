"""
Простое файловое хранилище состояния pre-MVP (без БД).

Всё состояние — один JSON-файл data/state.json:
  program     — текст утверждённой программы (или null)
  approved_at — ISO-timestamp утверждения
  progress    — {task_key: bool} состояние чекбоксов стажёра
  gaps        — [{ts, question, score}] вопросы без ответа в базе

При новом утверждении программы прогресс сбрасывается.
"""
import json
from datetime import datetime
from pathlib import Path

STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "state.json"


def _load() -> dict:
    if STATE_PATH.exists():
        with open(STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"program": None, "approved_at": None, "progress": {}, "gaps": []}


def _save(state: dict) -> None:
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def save_program(text: str) -> None:
    """Сохранить утверждённую программу, сбросить прогресс чекбоксов."""
    state = _load()
    state["program"] = text
    state["approved_at"] = datetime.now().isoformat()
    state["progress"] = {}
    _save(state)


def get_program() -> dict:
    state = _load()
    return {
        "program": state.get("program"),
        "approved_at": state.get("approved_at"),
    }


def set_task(task_key: str, checked: bool) -> None:
    state = _load()
    state.setdefault("progress", {})[task_key] = checked
    _save(state)


def get_progress() -> dict:
    return _load().get("progress", {})


def log_gap(question: str, score: float) -> None:
    """Записать вопрос, на который FAQ не нашёл ответа в базе."""
    state = _load()
    state.setdefault("gaps", []).append(
        {"ts": datetime.now().isoformat(), "question": question, "score": round(score, 3)}
    )
    _save(state)


def get_gaps() -> list:
    return _load().get("gaps", [])
