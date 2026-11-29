"""Local document build/list/query entry point, sharing the application service."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from enterprise_rag.config import RagError, Settings
from enterprise_rag.rag import KnowledgeBase
from enterprise_rag.schemas import QueryRequest


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline enterprise document retrieval")
    parser.add_argument("--index-dir", type=Path, default=Path("var/index"))
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--input-dir", type=Path, required=True)
    commands.add_parser("list")
    query = commands.add_parser("query")
    query.add_argument("--question", required=True)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--strategy", choices=["dense", "bm25", "hybrid"], default="dense")
    args = parser.parse_args()
    try:
        service = KnowledgeBase(Settings(index_dir=args.index_dir))
        if args.command == "build":
            result = service.build(args.input_dir).model_dump()
        elif args.command == "list":
            result = {"documents": [doc.model_dump() for doc in service.documents()]}
        else:
            request = QueryRequest.model_validate(
                {"question": args.question, "top_k": args.top_k, "strategy": args.strategy}
            )
            result = service.query(request).model_dump()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RagError, ValidationError, OSError) as exc:
        code = exc.code if isinstance(exc, RagError) else "INVALID_INPUT"
        message = (
            exc.message
            if isinstance(exc, RagError)
            else "Invalid input or inaccessible project file"
        )
        print(json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
