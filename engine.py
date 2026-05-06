import os
import time
from typing import List, Dict, Any

import numpy as np
import pdfplumber
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 500
OVERLAP = 50
TOP_K = 5


EMBED_PRICE_PER_1K = 0.00002  # text-embedding-3-small
CHAT_INPUT_PRICE_PER_1K = 0.00015  # gpt-4o-mini input
CHAT_OUTPUT_PRICE_PER_1K = 0.0006  # gpt-4o-mini output
USD_TO_INR = 83.0


def extract_text(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def chunk_text(text: str) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - OVERLAP
    return chunks


def embed(texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


vector_store: List[dict] = []
embedding_usage_tokens: int = 0


def build_index(pdf_path: str) -> int:
    """Extract → chunk → embed → store. Returns number of chunks."""
    global vector_store, embedding_usage_tokens

    text = extract_text(pdf_path)
    chunks = chunk_text(text)
    embeddings = embed(chunks)

    approx_tokens = sum(len(chunk) for chunk in chunks) // 4
    embedding_usage_tokens = approx_tokens

    vector_store = [
        {"text": chunk, "embedding": emb}
        for chunk, emb in zip(chunks, embeddings)
    ]

    return len(vector_store)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


def retrieve(question: str) -> List[str]:
    q_emb = embed([question])[0]

    scored = [
        (cosine_similarity(q_emb, item["embedding"]), item["text"])
        for item in vector_store
    ]
    scored.sort(reverse=True)
    return [text for _, text in scored[:TOP_K]]


def _estimate_cost_usd(
    prompt_tokens: int, completion_tokens: int, extra_embedding_tokens: int
) -> float:
    embed_cost = (extra_embedding_tokens / 1000.0) * EMBED_PRICE_PER_1K
    prompt_cost = (prompt_tokens / 1000.0) * CHAT_INPUT_PRICE_PER_1K
    completion_cost = (completion_tokens / 1000.0) * CHAT_OUTPUT_PRICE_PER_1K
    return embed_cost + prompt_cost + completion_cost


def answer(question: str) -> Dict[str, Any]:
    start = time.time()

    context_chunks = retrieve(question)
    context = "\n\n---\n\n".join(context_chunks)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using ONLY the context below. "
                    "If the answer is not in the context, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0,
    )

    elapsed = time.time() - start

    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
    total_tokens = getattr(usage, "total_tokens", prompt_tokens + completion_tokens)

    estimated_cost_usd = _estimate_cost_usd(
        prompt_tokens, completion_tokens, embedding_usage_tokens
    )
    estimated_cost_inr = estimated_cost_usd * USD_TO_INR

    answer_text = response.choices[0].message.content.strip()

    return {
        "answer": answer_text,
        "elapsed_seconds": elapsed,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "estimated_cost_inr": estimated_cost_inr,
    }
