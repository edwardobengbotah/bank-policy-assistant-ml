from pathlib import Path
import json
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

STORAGE_DIR = Path("storage")
EMBEDDINGS_FILE = STORAGE_DIR / "embeddings.npy"
CHUNKS_FILE = STORAGE_DIR / "chunks.json"
EMBEDDINGS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:1b"

def load_embedding_model():
    return SentenceTransformer(EMBEDDINGS_MODEL, device="cpu")

def normalise_rows(matrix):
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    lengths[lengths == 0] = 1
    return matrix / lengths

def load_index():
    if not EMBEDDINGS_FILE.exists() or not CHUNKS_FILE.exists():
        raise FileNotFoundError("Run python ingest.py first.")
    embeddings = np.load(EMBEDDINGS_FILE)
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)
    return embeddings, chunks

def retrieve(question, model, embeddings, chunks, top_k=3):
    vector = model.encode([question], convert_to_numpy=True)
    vector = normalise_rows(vector)[0]
    scores = embeddings @ vector
    positions = np.argsort(scores)[::-1][:top_k]
    results = []
    for position in positions:
        item = chunks[int(position)].copy()
        item["similarity"] = float(scores[position])
        results.append(item)
    return results

def build_prompt(question, results):
    extracts = []
    for number, item in enumerate(results, start=1):
        extracts.append(
            f"[Source {number}: {item['source']}, page {item['page']}]"
            f"{item['text']}"
        )
        context = "".join(extracts)
        return f"""You are a banking poilicy knowledge assistant.
        Use only the supplied policy extracts.
        If evidence is insufficient, say exactly:
        I cannot answer this from the supplied policy documents.
        Do not invent rules, deadlines, owners or exceptions.
        Cite factual statements with [Source 1], [Source 2], and so on.

        POLICY EXTRACTS
        {context}

        QUESTION
        {question}

        ANSWER
        """

def ask_ollama(prompt):
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"num_ctx": 2048, "temperature": 0.1},
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["response"].strip()