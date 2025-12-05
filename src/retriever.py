from typing import List, Dict, Any
from src.embedding import VectoreStore, EmbeddingManager

class RAGRetriever:

    def __init__(self, vectorstore: VectoreStore, embedding_manager: EmbeddingManager, top_k: int = 3):
        self.vectorstore = vectorstore
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        # print(f"Retrieving documents for query: '{query}'")
        # print(f"Top K: {top_k}, Score threshold: {score_threshold}")

        query_embedding = self.embedding_manager.generate_embedding([query])[0]

        try:
            results = self.vectorstore.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )

            retrieved_docs = []

            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i, (doc_id, documents, metadatas, distances) in enumerate(zip(ids, documents, metadatas, distances)):
                    similarity_score = 1 - distances  # Convert distance to similarity score
                    
                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            "id": doc_id,
                            "content": documents,
                            "metadata": metadatas,
                            "score": similarity_score,
                            "distances": distances,
                            "rank": i + 1
                        })
                # print(f"Retrieved {len(retrieved_docs)} documents after applying score threshold")
            else:
                print("No documents retrieved")
            
            return retrieved_docs
        
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []
