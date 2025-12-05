from typing import List, Dict, Any
import time
from src.retriever import RAGRetriever


class AdvancedRAGPipeline:
    def __init__(self, retriever: RAGRetriever, llm=None):
        self.retriever = retriever
        self.llm = llm
        self.history = []

    def query(self, question: str, top_k: int = 5, min_score: float = 0.2, stream: bool = False, summarize: bool = False) -> Dict[str, Any]:
        
        results = self.retriever.retrieve(question, top_k = top_k, score_threshold = min_score)
        if not results:
            answer = "No relevant context found."
            sources = []
            context = ""
        
        else:

            context = "\n\n".join([doc["content"] for doc in results])

            sources = [{
                'source': doc['metadata'].get('source_file', doc['metadata'].get('source', 'unknown')),
                'page': doc['metadata'].get('page', doc['metadata'].get('pages', 'unknown')),
                'score': doc['score'],
                'preview': doc['content'][:120] + '...'
            } for doc in results]


            if self.llm:
                prompt = f"""    - Ensure your answer directly addresses the question and is solely based on the provided context.
                                    - If the answer cannot be found in the context, state that the information is not available.
                                    - Format your answer in clear, concise paragraphs.
                Context: 
                {context}
                
                Question: {question}
                
                Answer:"""

                if stream:
                    print("Streaming answer:")
                    for i in range(0, len(prompt), 80):
                        print(prompt[i:i+80], end='', flush=True)
                        time.sleep(0.1)
                    print()
                
                response = self.llm.invoke([prompt])
                answer = response.content
            else:
                # Fallback: return context if no LLM available
                answer = f"Based on the retrieved context:\n\n{context[:500]}..."

        # citation = [f"[{i + 1}] {src['source']} (Page: {src['page']})" for i, src in enumerate(sources)]
        # answer_with_citation = answer + "\n\nCitations:\n" + "\n".join(citation) if citation else answer

        summary = None
        if summarize and answer:
            summary_prompt = f"Summarize the following answer concisely:\n\n{answer}\n\nSummary:"
            summary_response = self.llm.invoke([summary_prompt])
            summary = summary_response.content

        self.history.append({
            'question': question,
            'answer': answer,
            'sources': sources,
            'summary': summary,
        })

        return {
            'question': question,
            'answer': answer,
            'sources': sources,
            'summary': summary,
            'history': self.history
        }