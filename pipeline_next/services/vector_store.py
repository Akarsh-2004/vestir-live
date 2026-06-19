import json
import numpy as np
from typing import Any, Dict, List, Tuple
from pipeline_next.config import settings

class VectorStore:
    def __init__(self):
        self.index_dir = settings.vector_index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "embeddings.json"
        
        self.keywords_path = self.index_dir / "embedding_keywords.json"

        # In-memory mapping of item_id -> embedding vector
        self.embeddings: Dict[str, List[float]] = {}
        self.keyword_docs: Dict[str, str] = {}
        self.load()

    def _tokenize(self, value: str) -> List[str]:
        return [tok.strip().lower() for tok in value.replace(",", " ").split() if tok.strip()]

    def _rebuild_keyword_embeddings(self) -> None:
        if not self.keyword_docs:
            return
        docs_tokens: Dict[str, List[str]] = {
            item_id: self._tokenize(text) for item_id, text in self.keyword_docs.items()
        }
        vocab = sorted({tok for toks in docs_tokens.values() for tok in toks})
        if not vocab:
            return
        df: Dict[str, int] = {tok: 0 for tok in vocab}
        for toks in docs_tokens.values():
            for tok in set(toks):
                df[tok] += 1
        n_docs = max(1, len(docs_tokens))
        token_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
        for item_id, toks in docs_tokens.items():
            vec = np.zeros(len(vocab), dtype=np.float32)
            tf: Dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            for tok, count in tf.items():
                idx = token_to_idx[tok]
                idf = np.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
                vec[idx] = float(count) * float(idf)
            self.embeddings[item_id] = vec.tolist()

    def add_item(self, item_id: str, embedding: Any) -> None:
        """Adds/updates embedding vector or keyword text for TF-IDF embeddings."""
        if isinstance(embedding, str):
            self.keyword_docs[item_id] = embedding
            self._rebuild_keyword_embeddings()
        elif isinstance(embedding, list) and embedding and isinstance(embedding[0], str):
            self.keyword_docs[item_id] = ", ".join(embedding)
            self._rebuild_keyword_embeddings()
        else:
            self.embeddings[item_id] = list(embedding or [])
            self.keyword_docs.pop(item_id, None)
        self.save()

    def delete_item(self, item_id: str) -> None:
        """Deletes the embedding for a wardrobe item."""
        if item_id in self.embeddings:
            del self.embeddings[item_id]
        if item_id in self.keyword_docs:
            del self.keyword_docs[item_id]
            self._rebuild_keyword_embeddings()
        self.save()

    def search(self, query_embedding: List[float], top_k: int = 8) -> List[Tuple[str, float]]:
        """
        Performs a cosine similarity search against all stored wardrobe items.
        Returns a list of tuples containing (item_id, similarity_score).
        """
        if not self.embeddings:
            return []
            
        # Convert query embedding to NumPy array
        query = np.array(query_embedding, dtype=np.float32)
        norm_query = np.linalg.norm(query)
        if norm_query == 0:
            return []
            
        results = []
        for item_id, emb in self.embeddings.items():
            candidate = np.array(emb, dtype=np.float32)
            norm_cand = np.linalg.norm(candidate)
            if norm_cand == 0:
                continue
                
            # Cosine similarity calculation
            similarity = float(np.dot(query, candidate) / (norm_query * norm_cand))
            results.append((item_id, similarity))
            
        # Sort by similarity in descending order
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def save(self) -> None:
        """Saves the current index map to disk in JSON format."""
        try:
            with open(self.index_path, "w", encoding="utf-8") as f:
                json.dump(self.embeddings, f)
            with open(self.keywords_path, "w", encoding="utf-8") as f:
                json.dump(self.keyword_docs, f)
        except Exception as e:
            print(f"Error saving vector store embeddings index: {e}")

    def load(self) -> None:
        """Loads the index map from disk if it exists."""
        if self.index_path.exists():
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    self.embeddings = json.load(f)
            except Exception as e:
                print(f"Error loading vector store embeddings index: {e}. Starting fresh.")
                self.embeddings = {}
        if self.keywords_path.exists():
            try:
                with open(self.keywords_path, "r", encoding="utf-8") as f:
                    self.keyword_docs = json.load(f)
                self._rebuild_keyword_embeddings()
            except Exception as e:
                print(f"Error loading embedding keywords index: {e}.")
                self.keyword_docs = {}

# Global vector store instance
vector_store = VectorStore()
