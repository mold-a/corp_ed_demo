"""
RAG-движок на FAISS.

Логика safe-by-design FAQ:
  1. База разбивается на чанки по секциям (## заголовок).
  2. Каждый чанк превращается в вектор через Yandex text-search-doc.
  3. Запрос стажёра -> вектор через text-search-query.
  4. Ищем ближайшие чанки. Если лучшая близость НИЖЕ порога -> источника нет,
     возвращаем пустой контекст -> FAQ честно отказывает.
  5. Если выше порога -> отдаём найденные чанки в YandexGPT Lite как контекст.

Порог SIMILARITY_THRESHOLD — главный регулятор баланса
"утечка <-> ложный отказ". Это и есть содержательная ML-настройка продукта.
"""
import os
import re
import numpy as np
import faiss

from .yandex_client import embed, embed_query

# Косинусный порог: ниже него считаем, что релевантного источника в базе нет.
# Поднять -> меньше галлюцинаций, но больше ложных отказов. Подбирается на пилоте.
SIMILARITY_THRESHOLD = 0.40
TOP_K = 3

_index = None
_chunks: list[dict] = []


def _chunk_markdown(md_text: str) -> list[dict]:
    """Разбить базу на чанки по секциям '## Заголовок'."""
    parts = re.split(r"\n##\s+", md_text)
    chunks = []
    for part in parts:
        part = part.strip()
        if not part or part.startswith("#"):
            # пропускаем главный заголовок документа
            if part.startswith("# "):
                continue
        lines = part.split("\n", 1)
        title = lines[0].strip().lstrip("#").strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        if body:
            chunks.append({"title": title, "text": body})
    return chunks


def build_index(kb_path: str):
    """Построить FAISS-индекс из файла базы знаний. Вызывается один раз при старте."""
    global _index, _chunks
    with open(kb_path, encoding="utf-8") as f:
        md = f.read()

    _chunks = _chunk_markdown(md)
    vectors = []
    for ch in _chunks:
        vec = embed(ch["title"] + ". " + ch["text"])
        vectors.append(vec)

    mat = np.array(vectors, dtype="float32")
    faiss.normalize_L2(mat)  # нормализуем -> inner product == косинусная близость
    dim = mat.shape[1]
    _index = faiss.IndexFlatIP(dim)
    _index.add(mat)
    return len(_chunks)


def search(question: str):
    """
    Вернуть (context, sources, max_score).
    Если max_score < порога -> context пустой (источника нет).
    """
    if _index is None:
        raise RuntimeError("Индекс не построен. Вызовите build_index().")

    qvec = np.array([embed_query(question)], dtype="float32")
    faiss.normalize_L2(qvec)
    scores, idxs = _index.search(qvec, TOP_K)

    scores, idxs = scores[0], idxs[0]
    max_score = float(scores[0]) if len(scores) else 0.0

    if max_score < SIMILARITY_THRESHOLD:
        return "", [], max_score

    # берём только чанки выше порога
    selected = [(i, s) for i, s in zip(idxs, scores) if s >= SIMILARITY_THRESHOLD]
    context_parts = []
    sources = []
    for i, s in selected:
        ch = _chunks[i]
        context_parts.append(f"[{ch['title']}]\n{ch['text']}")
        sources.append({"title": ch["title"], "score": round(float(s), 3)})
    return "\n\n".join(context_parts), sources, max_score
