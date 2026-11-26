"""Command-line interface.

Examples:
    python main.py ingest
    python main.py ask "What is RAG?"
    python main.py chat
"""
import argparse
import sys
from pathlib import Path

from src.rag import RAGPipeline


def show(result: dict) -> None:
    print("\n" + result["answer"])
    print(f"\n--- Sources (mode: {result['mode']}) ---")
    for h in result["sources"]:
        page = f", p.{h['page']}" if h.get("page") else ""
        print(f"  * {h['source']}{page}  (score {h['score']:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Build the vector index from data/documents")
    p_ing.add_argument("--data", type=Path, default=None)
    p_ask = sub.add_parser("ask", help="Ask one question")
    p_ask.add_argument("question")
    sub.add_parser("chat", help="Interactive chat")
    args = parser.parse_args()

    rag = RAGPipeline()
    if args.cmd == "ingest":
        n = rag.build_index(args.data)
        print(f"Indexed {n} chunks into {rag.settings.index_dir}")
    elif args.cmd == "ask":
        show(rag.answer(args.question))
    else:
        print("RAG chat - type 'exit' to quit.")
        while True:
            try:
                q = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                sys.exit(0)
            if q.lower() in {"exit", "quit", "q"}:
                break
            if q:
                show(rag.answer(q))


if __name__ == "__main__":
    main()
