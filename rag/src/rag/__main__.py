"""CLI 데모: python -m rag [pdf_path] [--output ...] [--chunk-size ...] [--overlap ...]"""

import argparse
from pathlib import Path

from . import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, build_index, hybrid_search

# rag/ 프로젝트 루트 기준 절대경로 (실행 위치가 어디든 rag/data/를 가리키게 함)
_RAG_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PDF = _RAG_ROOT / "data" / "react.pdf"
_DEFAULT_OUTPUT = _RAG_ROOT / "data" / "chunks.jsonl"


def main():
    parser = argparse.ArgumentParser(description="arxiv PDF를 RAG용 청크로 분할 (문자 수 기준)")
    parser.add_argument("pdf_path", nargs="?", default=str(_DEFAULT_PDF), help=f"입력 PDF 경로 (기본값: {_DEFAULT_PDF})")
    parser.add_argument("--output", default=str(_DEFAULT_OUTPUT), help="출력 JSONL 경로")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="청크당 최대 문자 수")
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="청크 간 오버랩 문자 수")
    args = parser.parse_args()

    build_index(args.pdf_path, args.output, args.chunk_size, args.overlap)

    print("[하이브리드 BM25+벡터]", hybrid_search("what is React on this paper?", 3, source="react", min_page=1))


if __name__ == "__main__":
    main()
