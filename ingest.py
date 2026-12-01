print("STARTING INGEST.PY")

from pathlib import Path
import json
import re
import numpy as np
from pypdf import PdfReader
print("6 - pypdf imported")
from rag_utils import STORAGE_DIR, EMBEDDINGS_FILE, CHUNKS_FILE
print("7 - rag_utils constants imported")
from rag_utils import load_embedding_model, normalise_rows
print("8 - rag_utils functions imported")

POLICY_DIR = Path("data/policies")
CHUNKS_SIZE = 800
CHUNKS_OVERLAP = 120

def clean_text(text):
    text = text.replace("\u00ad", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def split_text(text):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNKS_SIZE, len(text))
        chunk = text[start:end]
        if end < len(text):
            stop = max(chunk.rfind(". "), chunk.rfind("? "))
            if stop > CHUNKS_SIZE * 0.6:
                end = start + stop + 1
                chunk = text[start:end]
        if len(chunk.strip()) >= 80:
            chunks.append(chunk.strip())
        if end == len(text):
            break
        start = max(end - CHUNKS_OVERLAP, start + 1)
    return chunks

def main():
    print("MAIN FUNCTION STARTED")

    pdf_files = sorted(POLICY_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError("Add PDFs to data/policies.")

    records = []
    for pdf_path in pdf_files:
        print(f"Reading {pdf_path.name}")
        reader = PdfReader(pdf_path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            for chunk_number, chunk in enumerate(split_text(text), start=1):
                records.append({
                    "source": pdf_path.name,
                    "page": page_number,
                    "chunk": chunk_number,
                    "text": chunk,
                })

        if not records:
            raise ValueError("No usable PDF text was extracted.")

        print("Loading embedding model...")
        model = load_embedding_model()
        print("Embedding model loaded.")

        texts = [record["text"] for record in records]
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=8,
        )
        embeddings = normalise_rows(embeddings)
        STORAGE_DIR.mkdir(exist_ok=True)
        np.save(EMBEDDINGS_FILE, embeddings)
        with open(CHUNKS_FILE, "w", encoding="utf-8") as file:
            json.dump(records, file, ensure_ascii=False, indent=2)
        print(f"Indexed {len(pdf_files)} PDFs and {len(records)} chunks.")



if __name__ == "__main__":
    main()