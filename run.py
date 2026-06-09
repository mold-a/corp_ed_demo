#!/usr/bin/env python
"""Точка входа: подгружает .env и запускает сервер."""
import os
from pathlib import Path

# простая загрузка .env без внешних зависимостей
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

import uvicorn

if __name__ == "__main__":
    # На хостинге (Render и т.п.) порт задаётся переменной окружения PORT,
    # и слушать нужно 0.0.0.0. Локально — обычный localhost:8000.
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST") or ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
