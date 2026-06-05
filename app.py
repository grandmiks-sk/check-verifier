import base64
import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY не найден. Проверь файл .env")

# Бесплатные модели с поддержкой изображений (fallback по порядку)
MODELS = [
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "moonshotai/kimi-k2.6:free",
    "google/gemma-4-31b-it:free",
]

app = FastAPI(title="Check Verifier")
app.mount("/static", StaticFiles(directory="static"), name="static")

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif", "application/pdf"}
MAX_FILE_SIZE = 20 * 1024 * 1024

EXTRACT_PROMPT = """Ты — финансовый аналитик. Проанализируй этот документ.

Извлеки ВСЕ транзакции/платежи и верни JSON в следующем формате:
{
  "transactions": [
    {
      "amount": <число>,
      "currency": "<KZT/RUB/USD/EUR>",
      "date": "<дата YYYY-MM-DD>",
      "sender": "<отправитель>",
      "recipient": "<получатель>",
      "description": "<описание платежа>",
      "reference": "<номер транзакции>",
      "type": "<incoming/outgoing/unknown>"
    }
  ],
  "source_type": "<receipt/bank_statement/transfer_screenshot/other>",
  "raw_notes": "<важные заметки>"
}

Верни ТОЛЬКО валидный JSON без markdown. Если не можешь распознать — {"transactions": [], "error": "описание проблемы"}.
"""


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:])
    if text.endswith("```"):
        text = text[:-3].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"transactions": [], "error": "Не удалось распознать данные", "raw": text}


async def extract_transactions(file_data: bytes, media_type: str) -> dict:
    b64 = base64.standard_b64encode(file_data).decode()
    content = [
        {"type": "text", "text": EXTRACT_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}},
    ]

    last_error = ""
    async with httpx.AsyncClient(timeout=90) as client:
        for model in MODELS:
            for attempt in range(3):  # до 3 попыток на каждую модель
                resp = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                    json={"model": model, "messages": [{"role": "user", "content": content}]},
                )
                data = resp.json()
                if resp.status_code == 200 and "choices" in data:
                    text = data["choices"][0]["message"]["content"]
                    result = parse_json(text)
                    # если транзакций нет но нет и ошибки — сохраним raw текст для отладки
                    if not result.get("transactions") and not result.get("error"):
                        result["raw"] = text[:300]
                    return result
                # 429 или 502 — пробуем следующую модель
                if resp.status_code in (429, 502):
                    last_error = f"{model}: {resp.status_code}"
                    break
                # другая ошибка — ждём и повторяем
                last_error = data.get("error", {}).get("message", "")[:100]
                import asyncio as _asyncio
                await _asyncio.sleep(2)

    return {"transactions": [], "error": f"Все модели временно недоступны. Попробуй ещё раз через минуту. ({last_error})"}


def compare_transactions(receipt_data: dict, statement_data: dict) -> dict:
    r_txns = receipt_data.get("transactions", [])
    s_txns = statement_data.get("transactions", [])

    if not r_txns:
        return {"status": "error", "message": receipt_data.get("error", "Не удалось извлечь транзакции из чека")}
    if not s_txns:
        return {"status": "error", "message": statement_data.get("error", "Не удалось извлечь транзакции из выписки")}

    results = []
    for r in r_txns:
        r_amount = r.get("amount")
        r_date = str(r.get("date", ""))[:10]
        r_ref = str(r.get("reference", ""))

        best_match = None
        best_score = 0

        for s in s_txns:
            score = 0
            try:
                if r_amount and s.get("amount"):
                    if abs(float(r_amount) - float(s["amount"])) < 0.01:
                        score += 50
            except (ValueError, TypeError):
                pass

            if r_date and str(s.get("date", ""))[:10] == r_date:
                score += 30

            s_ref = str(s.get("reference", ""))
            if r_ref and s_ref and (r_ref in s_ref or s_ref in r_ref):
                score += 40

            if score > best_score:
                best_score = score
                best_match = s

        if best_score >= 50:
            verdict, status = "✅ ПОДТВЕРЖДЕНО", "confirmed"
        elif best_score >= 30:
            verdict, status = "⚠️ ЧАСТИЧНОЕ СОВПАДЕНИЕ", "partial"
        else:
            verdict, status = "❌ НЕ НАЙДЕНО В ВЫПИСКЕ", "not_found"

        results.append({
            "receipt_transaction": r,
            "matched_statement_transaction": best_match,
            "match_score": best_score,
            "verdict": verdict,
            "status": status,
        })

    overall = (
        "confirmed" if all(r["status"] == "confirmed" for r in results) else
        "partial"   if any(r["status"] in ("confirmed", "partial") for r in results) else
        "not_found"
    )

    return {
        "status": overall,
        "results": results,
        "receipt_source": receipt_data.get("source_type", "unknown"),
        "statement_transactions_count": len(s_txns),
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(Path("static/index.html").read_text(encoding="utf-8"))


@app.post("/api/verify")
async def verify(
    receipt: UploadFile = File(...),
    statement: UploadFile = File(...),
):
    for f, label in [(receipt, "чека"), (statement, "выписки")]:
        if f.content_type not in ALLOWED_TYPES:
            raise HTTPException(400, f"Формат {label} не поддерживается. Используй PDF, JPG или PNG")

    r_data = await receipt.read()
    s_data = await statement.read()

    if len(r_data) > MAX_FILE_SIZE or len(s_data) > MAX_FILE_SIZE:
        raise HTTPException(400, "Файл слишком большой (максимум 20 МБ)")

    receipt_result   = await extract_transactions(r_data, receipt.content_type)
    statement_result = await extract_transactions(s_data, statement.content_type)
    comparison       = compare_transactions(receipt_result, statement_result)

    return {
        "receipt":    receipt_result,
        "statement":  statement_result,
        "comparison": comparison,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
