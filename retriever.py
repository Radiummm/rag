from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class Retriever:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.encoder = SentenceTransformer(model_name)
        self.index = None
        self.documents = []

    def build_index(self, documents: list[str]):
        self.documents = documents
        print("Encoding documents with SentenceTransformer...")
        embeddings = self.encoder.encode(documents, show_progress_bar=True)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        print("FAISS index built successfully.")

    def search(self, query: str, top_k: int = 1) -> list[str]:
        if self.index is None:
            raise RuntimeError("Index is not built yet. Call build_index first.")
        query_embedding = self.encoder.encode([query])
        faiss.normalize_L2(query_embedding)
        _, indices = self.index.search(query_embedding, top_k)
        return [self.documents[i] for i in indices[0]]