import os
import re
from typing import Any

import chromadb
import trafilatura
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

load_dotenv()

CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
COLLECTION_NAME = "bmu_summaries"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "openai/gpt-oss-120b"

app = FastAPI(title="BMU Semantic QA API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_collection = None
_embedding_model = None
_groq_client = None


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")


class RankedUrl(BaseModel):
    url: str
    score: float


class AskResponse(BaseModel):
    query: str
    answer: str
    top_results: list[RankedUrl]


def _require_env_vars() -> None:
    missing = [
        key
        for key, value in {
            "CHROMA_API_KEY": CHROMA_API_KEY,
            "CHROMA_TENANT": CHROMA_TENANT,
            "CHROMA_DATABASE": CHROMA_DATABASE,
            "GROQ_API_KEY": GROQ_API_KEY,
        }.items()
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")


def _get_resources() -> tuple[Any, SentenceTransformer, Groq]:
    global _collection, _embedding_model, _groq_client

    if _collection is not None and _embedding_model is not None and _groq_client is not None:
        return _collection, _embedding_model, _groq_client

    _require_env_vars()

    client = chromadb.CloudClient(
        api_key=CHROMA_API_KEY,
        tenant=CHROMA_TENANT,
        database=CHROMA_DATABASE,
    )
    _collection = client.get_or_create_collection(name=COLLECTION_NAME)
    _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    _groq_client = Groq(api_key=GROQ_API_KEY)

    return _collection, _embedding_model, _groq_client


def _keyword_score(query: str, text: str) -> float:
    query_words = set(re.findall(r"\w+", query.lower()))
    text_words = set(re.findall(r"\w+", text.lower()))
    if not query_words:
        return 0.0
    overlap = query_words.intersection(text_words)
    return len(overlap) / len(query_words)


def _rank_results(
    query: str,
    documents: list[str],
    metadatas: list[dict[str, Any]],
    distances: list[float],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        semantic_sim = 1 - dist
        kw_score = _keyword_score(query, doc)
        final_score = (0.68 * semantic_sim) + (0.32 * kw_score)
        ranked.append(
            {
                "summary": doc,
                "url": meta.get("url", ""),
                "score": float(final_score),
            }
        )

    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def _build_answer(query: str) -> AskResponse:
    collection, embedding_model, groq_client = _get_resources()

    query_clean = query.strip().lower()
    query_embedding = embedding_model.encode([query_clean]).tolist()

    results = collection.query(query_embeddings=query_embedding, n_results=10)
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not documents:
        raise HTTPException(status_code=404, detail="No matching documents found in Chroma")

    final_results = _rank_results(query_clean, documents, metadatas, distances, top_k=3)

    top_url = final_results[0]["url"]
    if not top_url:
        raise HTTPException(status_code=500, detail="Top result has no URL metadata")

    downloaded = trafilatura.fetch_url(top_url)
    if downloaded is None:
        raise HTTPException(status_code=502, detail=f"Failed to fetch URL content: {top_url}")

    clean_text = trafilatura.extract(downloaded)
    if not clean_text:
        raise HTTPException(status_code=502, detail=f"No extractable content from URL: {top_url}")

    context = clean_text[:4000]
    prompt = f"""
You are an intelligent assistant.

Answer the user's question strictly using the provided context.
If the answer is not present, say "Not found in context".
Keep the answer concise and direct.
Do not use markdown formatting.

Context:
{context}

Question:
{query_clean}
"""

    response = groq_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You answer questions based only on provided context.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    answer = response.choices[0].message.content or "Not found in context"
    return AskResponse(
        query=query_clean,
        answer=answer,
        top_results=[
            RankedUrl(url=item["url"], score=item["score"])
            for item in final_results
        ],
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        return _build_answer(request.query)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("semantic:app", host="127.0.0.1", port=8000, reload=False)