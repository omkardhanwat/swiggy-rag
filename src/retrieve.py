import os
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class Retriever:
    import os

class Retriever:
    def __init__(self, vector_path="vector_store"):
        base_dir = os.path.dirname(os.path.dirname(__file__))
        full_path = os.path.join(base_dir, vector_path)

        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.read_index(os.path.join(full_path, "index.faiss"))

        with open(os.path.join(full_path, "metadata.pkl"), "rb") as f:
            self.metadata = pickle.load(f)

    def retrieve(self, query, top_k=8, min_score=0.45):
        query_vec = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(np.array(query_vec), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if score >= min_score:
                results.append({
                    "score": float(score),
                    "text": self.metadata[idx]["text"],
                    "page": self.metadata[idx]["page"]
                })
        return results