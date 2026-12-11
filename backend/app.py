import os
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

APP_NAME = "Gcodea AI API"
API_KEY = os.getenv("LLM_API_KEY", "").strip()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")

app = FastAPI(title=APP_NAME, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=12000)
    language: Literal["auto", "python", "javascript", "typescript", "html", "css"] = "auto"

class GenerateResponse(BaseModel):
    model: str
    content: str

SYSTEM_PROMPT = """You are Gcodea, a coding-focused AI assistant.
Analyze the user's software request, state assumptions briefly, and produce a practical solution.
Prefer complete runnable code, explain files and setup, and never claim code was executed or tested unless tools actually did so.
If multiple files are needed, clearly label each file path and provide its full contents.
Do not provide secrets or ask the user to paste private API keys into chat."""

@app.get("/health")
async def health():
    return {"ok": True, "service": APP_NAME, "model_configured": bool(MODEL)}

@app.post("/api/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="LLM_API_KEY 환경변수를 설정해야 합니다. 키는 서버 환경변수에만 저장하세요."
        )

    user_text = req.prompt.strip()
    if req.language != "auto":
        user_text += f"\n\n주요 언어/기술: {req.language}"

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.2,
    }

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(
                f"{BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty model response")
        return GenerateResponse(model=data.get("model", MODEL), content=content.strip())
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        detail = "모델 제공자 요청이 실패했습니다."
        if status in (401, 403):
            detail = "API 키 또는 제공자 권한을 확인하세요."
        elif status == 429:
            detail = "모델 제공자의 사용량 제한 또는 과금 한도에 도달했습니다."
        raise HTTPException(status_code=502, detail=detail) from exc
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        raise HTTPException(status_code=502, detail="모델 응답을 처리하지 못했습니다.")

