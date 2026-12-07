import os
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from huggingface_hub import InferenceClient
from pydantic import BaseModel

from retriever import hybrid_search, keyword_search, semantic_search


def load_local_env() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


load_local_env()

CANDIDATE_MODELS = [
    m.strip()
    for m in os.getenv(
        "HF_MODELS",
        "Qwen/Qwen2.5-7B-Instruct,mistralai/Mistral-7B-Instruct-v0.3,meta-llama/Llama-3.1-8B-Instruct",
    ).split(",")
    if m.strip()
]

app = FastAPI(title="CampusHelp AI Backend")

SYSTEM_GROUNDED_PROMPT = (
    "You are CampusHelp AI. Answer the student's question using ONLY the provided "
    "context. Cite the Chunk ID(s) used. If the answer is not in the context, "
    "reply: 'I could not find this information in the campus handbook.'"
)


class AskRequest(BaseModel):
    query: str
    search_mode: Literal["keyword", "semantic", "hybrid", "none"] = "hybrid"


class SourceChunk(BaseModel):
    id: str
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


def get_hf_client() -> InferenceClient:
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise HTTPException(
            status_code=500,
            detail="HF_TOKEN environment variable is not set.",
        )
    return InferenceClient(api_key=token)


def generate_chat_completion(
    client: InferenceClient, messages: list[dict], temperature: float
) -> str:
    errors: list[str] = []
    for model_id in CANDIDATE_MODELS:
        try:
            completion = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=400,
            )
            content = completion.choices[0].message.content or ""
            if content.strip():
                return content.strip()
        except Exception as exc:
            errors.append(f"{model_id}: {exc}")
            continue
    raise HTTPException(
        status_code=502,
        detail=" | ".join(errors) if errors else "All candidate models failed.",
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    client = get_hf_client()

    if payload.search_mode == "none":
        answer_text = generate_chat_completion(
            client,
            messages=[{"role": "user", "content": query}],
            temperature=0.2,
        )
        return AskResponse(answer=answer_text, sources=[])

    if payload.search_mode == "keyword":
        raw_sources = keyword_search(query, k=3)
    elif payload.search_mode == "semantic":
        raw_sources = semantic_search(query, k=3)
    else:
        raw_sources = hybrid_search(query, k=3)

    sources = [SourceChunk(id=s["id"], text=s["text"]) for s in raw_sources]
    context_block = "\n\n".join(f"[{s.id}]\n{s.text}" for s in sources)

    user_prompt = (
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n"
        "Answer using only the context above and cite the Chunk ID(s)."
    )

    answer_text = generate_chat_completion(
        client,
        messages=[
            {"role": "system", "content": SYSTEM_GROUNDED_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return AskResponse(answer=answer_text, sources=sources)
