import pandas as pd
from rag_qa import RAG

rag = RAG()
df = pd.read_csv("tests/test_questions.csv")

for q in df["question"]:
    result = rag.answer(q)
    print("\nQ:", q)
    print("A:", result["answer"])