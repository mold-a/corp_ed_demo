"""
Клиент для Yandex Cloud Foundation Models:
- text-search эмбеддинги (для индексации базы и запросов)
- YandexGPT Lite (для генерации ответа из найденного контекста)

Документация:
  Эмбеддинги: https://yandex.cloud/ru/docs/foundation-models/concepts/embeddings
  Текстовая генерация: https://yandex.cloud/ru/docs/foundation-models/concepts/yandexgpt/models
"""
import os
import time
import requests

# ──────────────────────────────────────────────────────────────────────────
# КЛЮЧИ. Заполните через переменные окружения (см. .env.example) или впишите тут.
#   YC_API_KEY   — API-ключ сервисного аккаунта с ролью ai.languageModels.user
#   YC_FOLDER_ID — идентификатор каталога в Yandex Cloud
# ──────────────────────────────────────────────────────────────────────────
YC_API_KEY = os.getenv("YC_API_KEY", "")
YC_FOLDER_ID = os.getenv("YC_FOLDER_ID", "")

EMBED_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/textEmbedding"
COMPLETION_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

# Два разных типа эмбеддинга: для документов и для запросов (так рекомендует Yandex)
EMB_DOC = "text-search-doc"
EMB_QUERY = "text-search-query"


def _headers():
    api_key = YC_API_KEY.strip()
    folder_id = YC_FOLDER_ID.strip()

    if not api_key or not folder_id:
        raise RuntimeError(
            "Не заданы YC_API_KEY / YC_FOLDER_ID. "
            "Скопируйте .env.example в .env и впишите ключи Yandex Cloud."
        )

    # HTTP-заголовки кодируются только в latin-1. Реальные ключи Yandex —
    # всегда латиница (folder id вида b1g..., ключ вида AQVN...). Если сюда
    # попала кириллица — значит в .env остался русский плейсхолдер или вписано
    # название каталога вместо его ID.
    for name, val in (("YC_API_KEY", api_key), ("YC_FOLDER_ID", folder_id)):
        try:
            val.encode("ascii")
        except UnicodeEncodeError:
            raise RuntimeError(
                f"{name} содержит нелатинские символы — это не настоящий ключ Yandex. "
                f"Проверьте .env: folder ID выглядит как 'b1g...', API-ключ как 'AQVN...'. "
                f"Не вписывайте русское название каталога и не оставляйте плейсхолдер."
            )

    return {
        "Authorization": f"Api-Key {api_key}",
        "x-folder-id": folder_id,
        "Content-Type": "application/json",
    }


def embed(text: str, text_type: str = EMB_DOC) -> list[float]:
    """Вернуть вектор эмбеддинга для текста."""
    model_uri = f"emb://{YC_FOLDER_ID}/{text_type}/latest"
    payload = {"modelUri": model_uri, "text": text}
    for attempt in range(3):
        resp = requests.post(EMBED_URL, headers=_headers(), json=payload, timeout=30)
        if resp.status_code == 429:  # rate limit
            time.sleep(1 + attempt)
            continue
        resp.raise_for_status()
        return resp.json()["embedding"]
    resp.raise_for_status()


def embed_query(text: str) -> list[float]:
    return embed(text, EMB_QUERY)


def generate_answer(question: str, context: str) -> str:
    """
    Сгенерировать ответ YandexGPT Lite СТРОГО из переданного контекста.
    Если ответа в контексте нет — модель обязана отказаться.
    Это и есть ядро safe-by-design FAQ: source-grounded, без галлюцинаций.
    """
    system_prompt = (
        "Ты — ассистент для стажёра отдела маркетинга. "
        "Отвечай ТОЛЬКО на основе предоставленных материалов отдела. "
        "Если в материалах нет точного ответа на вопрос — ответь дословно: "
        "'В материалах нет точного ответа, уточните у руководителя.' "
        "Не придумывай, не дополняй из общих знаний, не давай советов вне материалов. "
        "Отвечай кратко и по делу, на русском языке."
    )
    user_text = (
        f"Материалы отдела:\n\"\"\"\n{context}\n\"\"\"\n\n"
        f"Вопрос стажёра: {question}\n\n"
        f"Ответ строго по материалам:"
    )
    payload = {
        "modelUri": f"gpt://{YC_FOLDER_ID}/yandexgpt-lite/latest",
        "completionOptions": {"stream": False, "temperature": 0.1, "maxTokens": 600},
        "messages": [
            {"role": "system", "text": system_prompt},
            {"role": "user", "text": user_text},
        ],
    }
    resp = requests.post(COMPLETION_URL, headers=_headers(), json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["result"]["alternatives"][0]["message"]["text"].strip()


def generate_program(brief: dict) -> str:
    """
    Сгенерировать черновик программы адаптации 30/60/90 из брифа руководителя.
    Возвращает текст в формате, который фронт распарсит по фазам.
    """
    system_prompt = (
        "Ты — методист по адаптации персонала. По брифу руководителя составь "
        "программу адаптации стажёра на 3 фазы: 30, 60 и 90 дней (Погружение, "
        "Применение, Самостоятельность). Для КАЖДОЙ фазы дай ровно 4 блока с "
        "такими заголовками: 'Цели:', 'Материалы:', 'Задачи:', 'Критерии успеха:'. "
        "Внутри блока — короткие пункты с новой строки через '- '. "
        "Раздели фазы строкой '=== ФАЗА N: Название ==='. "
        "Будь конкретным под роль и уровень из брифа. Только русский язык."
    )
    user_text = (
        f"Роль: {brief.get('role','')}\n"
        f"Уровень стажёра: {brief.get('level','')}\n"
        f"Цели стажировки: {brief.get('goals','')}\n"
        f"Инструменты и материалы отдела: {brief.get('tools','')}\n"
        f"Ожидаемый результат к концу: {brief.get('outcome','')}\n"
    )
    payload = {
        "modelUri": f"gpt://{YC_FOLDER_ID}/yandexgpt-lite/latest",
        "completionOptions": {"stream": False, "temperature": 0.4, "maxTokens": 2000},
        "messages": [
            {"role": "system", "text": system_prompt},
            {"role": "user", "text": user_text},
        ],
    }
    resp = requests.post(COMPLETION_URL, headers=_headers(), json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["result"]["alternatives"][0]["message"]["text"].strip()
