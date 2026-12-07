"""Am I the A-hole? local MVP API.

OCR and model dependencies are loaded lazily. Set OPENAI_API_KEY to enable an
LLM verdict; otherwise a transparent rule-based fallback keeps the demo usable.
"""
from __future__ import annotations

import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
STATIC_DIR = BASE / "static"
if not STATIC_DIR.is_dir():
    # GitHub's browser uploader is file-based, so a flat upload remains usable.
    STATIC_DIR = BASE
app = FastAPI(title="Am I the A-hole?", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class Message(BaseModel):
    speaker: str
    text: str
    timestamp: str | None = None


class AnalyzeRequest(BaseModel):
    conversation: list[Message]
    speakers: list[str] = Field(default_factory=list)


TOXIC = {
    "insult": ("idiot", "stupid", "dumb", "loser", "pathetic", "useless", "moron", "shut up"),
    "aggression": ("hate you", "fuck you", "screw you", "leave me alone", "you always", "you never"),
    "dismissive": ("whatever", "get over it", "you're too sensitive", "calm down", "not my problem"),
    "manipulation": ("after all i've done", "if you loved me", "you're making me", "everyone agrees", "i guess i'm just", "must be nice"),
}


def classify(text: str) -> tuple[float, list[str]]:
    lower = text.lower()
    hits = [kind for kind, terms in TOXIC.items() if any(term in lower for term in terms)]
    # Optional HF classifier: cross-encoder/toxic-bert, loaded only when enabled.
    if os.getenv("USE_HF_CLASSIFIER") == "1":
        try:
            from transformers import pipeline  # type: ignore
            global _hf_pipe
            if _hf_pipe is None:
                _hf_pipe = pipeline("text-classification", model="unitary/toxic-bert")
            result = _hf_pipe(text[:512])[0]
            if result["label"].lower().startswith("toxic") and result["score"] > .65:
                hits.append("toxic language")
        except Exception:
            pass
    return min(.98, .28 * len(set(hits)) + .12 if hits else .03), list(dict.fromkeys(hits))


_hf_pipe: Any = None


def _ocr_image(data: bytes) -> tuple[list[dict[str, Any]], str]:
    """Try PaddleOCR then EasyOCR; preserve box geometry for left/right authorship."""
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(data)
            tmp = f.name
        try:
            from paddleocr import PaddleOCR  # type: ignore
            global _paddle
            if _paddle is None:
                _paddle = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            result = _paddle.ocr(tmp, cls=True)
            rows = []
            for line in (result[0] or []):
                box, (text, conf) = line
                rows.append({"text": text, "confidence": float(conf), "x": sum(p[0] for p in box) / len(box), "y": sum(p[1] for p in box) / len(box)})
            return rows, "PaddleOCR"
        except Exception as exc:
            # PaddleOCR 3.x brings in a dependency chain with native extensions
            # that may be blocked by Windows App Control. Give setup guidance.
            paddle_error = exc
        else:
            return rows, "PaddleOCR"
        try:
            import easyocr  # type: ignore
            global _easy_reader
            if _easy_reader is None:
                _easy_reader = easyocr.Reader(["en"], gpu=False)
            rows = [{"text": text, "confidence": float(conf), "x": sum(p[0] for p in box) / len(box), "y": sum(p[1] for p in box) / len(box)} for box, text, conf in _easy_reader.readtext(tmp)]
            return rows, "EasyOCR"
        except Exception as easy_exc:
            detail = f"Screenshot reading did not start ({type(paddle_error).__name__}: {paddle_error}; {type(easy_exc).__name__}: {easy_exc}). Close this window and double-click Start Am I the A-hole.bat again to finish setup."
            raise HTTPException(503, detail)
    finally:
        if tmp:
            Path(tmp).unlink(missing_ok=True)


_paddle: Any = None
_easy_reader: Any = None


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "Please upload a screenshot image.")
    data = await file.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(413, "Screenshot must be under 15 MB.")
    rows, engine = _ocr_image(data)
    rows.sort(key=lambda r: (r["y"], r["x"]))
    if not rows:
        raise HTTPException(422, "No readable text found. Try a sharper screenshot.")
    # Screen layouts put outgoing messages on the right. Label by horizontal midpoint.
    max_x = max(r["x"] for r in rows) or 1
    split = max_x * .52
    messages = [Message(speaker="You" if r["x"] > split else "Them", text=r["text"]) for r in rows]
    return {"conversation": [m.model_dump() for m in messages], "speakers": ["You", "Them"], "metadata": {"ocr_engine": engine, "message_count": len(messages), "note": "Speaker labels are estimated from left/right bubble alignment; review before analyzing."}}


def fallback_verdict(messages: list[Message], scores: list[dict[str, Any]]) -> dict[str, Any]:
    per_speaker = Counter()
    for m, s in zip(messages, scores):
        per_speaker[m.speaker] += s["score"]
    worst = sorted(per_speaker.items(), key=lambda x: x[1], reverse=True)
    if not scores or max((s["score"] for s in scores), default=0) < .12:
        verdict = "NAH"
        explanation = "Based on the wording provided, I don't see a clear pattern of harmful behavior. There may still be context missing, so treat this as a conversation starter rather than a ruling."
    elif len(worst) > 1 and worst[0][1] > 0 and worst[1][1] > 0 and worst[0][1] / max(worst[1][1], .01) < 1.8:
        verdict = "ESH"
        explanation = "Both people used language that can make a disagreement feel hostile or invalidating. Each person has a part in repairing the conversation."
    else:
        verdict = "YTA" if worst and worst[0][0].lower() in ("you", "speaker 1") else "NTA"
        name = worst[0][0] if worst else "one person"
        explanation = f"{name} has the clearest concerning language in this excerpt. The detected phrasing may be insulting, aggressive, dismissive, or pressuring. A full verdict needs the surrounding context and each person's perspective."
    problematic = [{"index": i, "speaker": m.speaker, "text": m.text, "score": scores[i]["score"], "signals": scores[i]["signals"]} for i, m in enumerate(messages) if scores[i]["score"] >= .12]
    speakers = list(dict.fromkeys(m.speaker for m in messages))
    perspectives = {s: ("You may have felt hurt, pressured, or unheard; consider naming the specific impact and what you need." if s.lower() in ("you", "speaker 1") else "They may have been reacting to frustration or missing context; that can explain a reaction without excusing hurtful wording.") for s in speakers}
    return {"verdict": verdict, "explanation": explanation, "problematic_messages": problematic, "perspectives": perspectives, "disclaimer": "AI-assisted reflection, not an objective or clinical judgment. Results depend on OCR accuracy and context."}


async def llm_verdict(messages: list[Message], scores: list[dict[str, Any]]) -> dict[str, Any] | None:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        from openai import AsyncOpenAI  # type: ignore
        client = AsyncOpenAI(api_key=key)
        payload = [{"speaker": m.speaker, "text": m.text, "signals": scores[i]["signals"]} for i, m in enumerate(messages)]
        response = await client.chat.completions.create(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), response_format={"type": "json_object"}, messages=[
            {"role": "system", "content": "You are a balanced conversation mediator, not a judge of a person's worth. Analyze only the supplied conversation. Return JSON keys verdict (NTA/YTA/ESH/NAH), explanation, problematic_messages (array of {index,speaker,text,score,signals}), perspectives (object keyed by speaker), disclaimer. Be cautious, state uncertainty, distinguish impact from intent, and never infer facts not shown."},
            {"role": "user", "content": str(payload)}])
        import json
        result = json.loads(response.choices[0].message.content or "{}")
        return result if result.get("verdict") in {"NTA", "YTA", "ESH", "NAH"} else None
    except Exception:
        return None


@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    if not request.conversation:
        raise HTTPException(422, "Add at least one message before analyzing.")
    scores = []
    for m in request.conversation:
        score, signals = classify(m.text)
        scores.append({"score": round(score, 2), "signals": signals})
    result = await llm_verdict(request.conversation, scores)
    result = result or fallback_verdict(request.conversation, scores)
    result["classification"] = [{"index": i, "speaker": m.speaker, **scores[i]} for i, m in enumerate(request.conversation)]
    return result


@app.get("/health")
def health():
    return {"ok": True, "llm_enabled": bool(os.getenv("OPENAI_API_KEY")), "ocr": "PaddleOCR or EasyOCR (lazy loaded)"}
