import pickle
import numpy as np
import faiss
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict
from rank_bm25 import BM25Okapi
import re

# Try to import sentence_transformers
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

app = FastAPI(title="Document Retrieval Service")

class SearchQuery(BaseModel):
    query: str
    top_k: int = 5
    filter_metadata: Optional[Dict] = None

class DocumentChunk(BaseModel):
    content: str
    metadata: Dict
    score: float
    source: str

class RetrievalService:
    def __init__(self):
        self.indices = []
        self.all_documents = []
        self.bm25 = None
        self.models = {}
        self.load_indexes()

    def load_indexes(self):
        file_paths = ["pdf_index_enhanced1.pkl", "pdf_index_enhanced2.pkl", "pdf_index_enhanced3.pkl"]
        for path in file_paths:
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                    model_name = data['model']
                    documents = data['documents']
                    embeddings = data['embeddings'].astype('float32')

                    # Initialize FAISS index
                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatIP(dimension)
                    faiss.normalize_L2(embeddings)
                    index.add(embeddings)

                    self.indices.append({
                        "index": index,
                        "documents": documents,
                        "model_name": model_name
                    })
                    self.all_documents.extend(documents)
            except Exception as e:
                print(f"Error loading {path}: {e}")

        if self.all_documents:
            tokenized_corpus = [self._tokenize(doc.page_content) for doc in self.all_documents]
            self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text):
        return re.sub(r'[^\w\s]', '', text.lower()).split()

    def get_model(self, model_name):
        if SentenceTransformer is None:
            return None
        if model_name not in self.models:
            self.models[model_name] = SentenceTransformer(model_name)
        return self.models[model_name]

    def _matches_filter(self, metadata, filters):
        if not filters:
            return True
        for k, v in filters.items():
            if metadata.get(k) != v:
                return False
        return True

    def search(self, query: str, top_k: int = 5, filters: Optional[Dict] = None):
        results = []

        # 1. Semantic Search
        for item in self.indices:
            model = self.get_model(item['model_name'])
            if model:
                query_embedding = model.encode([query]).astype('float32')
                faiss.normalize_L2(query_embedding)
                scores, indices = item['index'].search(query_embedding, top_k * 2)

                for score, idx in zip(scores[0], indices[0]):
                    if idx < len(item['documents']):
                        doc = item['documents'][idx]
                        if self._matches_filter(doc.metadata, filters):
                            results.append({
                                "content": doc.page_content,
                                "metadata": doc.metadata,
                                "score": float(score),
                                "method": "semantic"
                            })

        # 2. Keyword Search (BM25)
        if self.bm25:
            tokenized_query = self._tokenize(query)
            bm25_scores = self.bm25.get_scores(tokenized_query)
            top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k * 5]

            max_bm25 = np.max(bm25_scores) if len(bm25_scores) > 0 and np.max(bm25_scores) > 0 else 1.0

            for idx in top_bm25_indices:
                score = bm25_scores[idx]
                if score > 0:
                    doc = self.all_documents[idx]
                    if self._matches_filter(doc.metadata, filters):
                        # Normalize BM25 to 0-1 range roughly based on max score in this result set
                        norm_score = float(score) / max_bm25
                        results.append({
                            "content": doc.page_content,
                            "metadata": doc.metadata,
                            "score": norm_score,
                            "method": "keyword"
                        })

        # Deduplicate and sort
        seen_content = set()
        unique_results = []
        # Group by content to merge scores if found by both methods
        merged_results = {}
        for r in results:
            content = r['content']
            if content not in merged_results:
                merged_results[content] = r
            else:
                # If found by both, take the better score or combine
                merged_results[content]['score'] = max(merged_results[content]['score'], r['score'])
                merged_results[content]['method'] = "hybrid"

        sorted_results = sorted(merged_results.values(), key=lambda x: x['score'], reverse=True)

        for r in sorted_results:
            if len(unique_results) >= top_k:
                break
            unique_results.append(r)

        return unique_results

retriever = RetrievalService()

@app.post("/search", response_model=List[DocumentChunk])
async def search_documents(query: SearchQuery):
    try:
        results = retriever.search(query.query, query.top_k, query.filter_metadata)
        formatted_results = []
        for r in results:
            formatted_results.append(DocumentChunk(
                content=r['content'],
                metadata=r['metadata'],
                score=r['score'],
                source=r['metadata'].get('source', 'unknown')
            ))
        return formatted_results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
