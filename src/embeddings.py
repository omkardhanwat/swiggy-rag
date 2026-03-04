import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
# src/embeddings.py (top)
from ingest import ingest_pdf

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class EmbeddingEngine:
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)

def build_vector_store(chunks, save_path="vector_store"):
    engine = EmbeddingEngine()
    texts = [c["text"] for c in chunks]
    embeddings = engine.embed(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings))

    faiss.write_index(index, f"{save_path}/index.faiss")

    with open(f"{save_path}/metadata.pkl", "wb") as f:
        pickle.dump(chunks, f)

if __name__ == "__main__":
    from ingest import ingest_pdf

    chunks = ingest_pdf("data/swiggy_annual_report.pdf")
    build_vector_store(chunks)

    print("Vector store built successfully.")