# src/rag_qa.py (top)
from retrieve import Retriever
import ollama

SYSTEM_PROMPT = """
You are a factual assistant.

Answer ONLY using the provided context.

If the answer is not explicitly present in the context, reply EXACTLY:

I don't know — the Swiggy Annual Report does not contain this information.

When extracting financial numbers:
- Return the number exactly as written.
- Do NOT infer currency.
- Do NOT infer units.
- Do NOT add interpretations.
- Do NOT add explanations.

Return only the exact value if it is a numeric answer. 
"""

class RAG:
    def __init__(self):
        self.retriever = Retriever()

    def answer(self, query):
        contexts = self.retriever.retrieve(query, top_k=8)

        context_text = "\n\n".join(
            [f"(Page {c['page']}) {c['text']}" for c in contexts]
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"""
Context:
{context_text}

Question:
{query}

Answer:
"""}
        ]

        response = ollama.chat(
            model="mistral",
            messages=messages,
            options={
                "temperature": 0,
                "num_predict": 300
            }
        )

        return {
            "answer": response["message"]["content"],
            "sources": contexts
        }