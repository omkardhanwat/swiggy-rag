import os
import sys
sys.path.append(os.path.dirname(__file__))
# src/cli.py (top)
from rag_qa import RAG
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True)
    args = parser.parse_args()

    rag = RAG()
    result = rag.answer(args.query)

    print("\n=== ANSWER ===\n")
    print(result["answer"])

    print("\n=== SOURCES ===\n")
    for s in result["sources"]:
        print(f"Page {s['page']} | Score: {round(s['score'],3)}")
        print(s["text"][:300])
        print("-"*50)

if __name__ == "__main__":
    main()