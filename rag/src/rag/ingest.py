"""arxiv PDF -> RAG용 청크 분할 (오프라인 인덱싱 파이프라인)

cross-encoder로 재랭킹만 할 거라 임베딩 토큰 제한을 정밀하게 맞출 필요가 없어서
tiktoken 없이 문자 수 기준으로 문단 -> 문장 순으로 자연스럽게 나눠서 저장만 합니다.
"""

import json
import re
import uuid
from pathlib import Path

from pypdf import PdfReader

# ---------- 1. PDF 텍스트 추출 ----------


def extract_pages(pdf_path: str) -> list[dict]:
    """페이지 단위로 텍스트를 추출한다. 각 항목은 {page, text}."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = clean_text(text)
        if text.strip():
            pages.append({"page": i + 1, "text": text})
    return pages


def clean_text(text: str) -> str:
    """PDF 추출 시 흔한 잡음(하이픈 줄바꿈, 과도한 공백 등) 정리."""
    text = re.sub(r"-\n(?=\w)", "", text)  # "infor-\nmation" -> "information"
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # 문장 중간 줄바꿈만 공백으로
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- 2. 문단/문장 분할 유틸 ----------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_into_sentences(paragraph: str) -> list[str]:
    sentences = _SENTENCE_SPLIT.split(paragraph)
    return [s.strip() for s in sentences if s.strip()]


def split_into_paragraphs(text: str) -> list[str]:
    paras = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paras if p.strip()]


# ---------- 2b. 추출 깨짐(garbled text) 필터 ----------
# 임베디드 폰트/도식 캡션 등에서 pypdf가 cmap 매핑에 실패하면
#  (1) 제어문자가 잔뜩 섞이거나
#  (2) 글리프가 엉뚱한 알파벳으로 밀려 매핑되어(예: "WKH"=THE) 사람은 못 읽지만
#     알파벳 비율은 높은 문자열이 나온다.
# (1)은 제어문자 밀도로 걸러낸다.

# 정상 산문에는 사실상 없는 제어문자(줄바꿈·탭 제외)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def is_garbled(text: str, max_ctrl_ratio: float = 0.02) -> bool:
    """제어문자 밀도가 높으면 추출 깨짐으로 간주한다."""
    if not text:
        return True
    ctrl = len(_CTRL_RE.findall(text))
    return (ctrl / len(text)) > max_ctrl_ratio


# ---------- 3. 청킹 로직 (문자 수 기준) ----------

DEFAULT_CHUNK_SIZE = 250
DEFAULT_CHUNK_OVERLAP = 30  # size의 10~20% 정도가 적당


def chunk_pages(
    pages: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    source: str = "",
) -> list[dict]:
    """
    문단 -> (너무 길면) 문장 단위로 잘게 쪼갠 뒤,
    chunk_size(문자 수) 를 넘지 않는 선에서 그리디하게 합쳐서 청크를 만든다.
    청크 사이에는 chunk_overlap 만큼 문장을 겹쳐서 문맥 단절을 줄인다.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap({chunk_overlap})은 chunk_size({chunk_size})보다 작아야 합니다 "
            "(같거나 크면 동일 청크가 반복 flush되어 무한루프에 빠짐)"
        )

    units: list[tuple[str, int]] = []
    for page in pages:
        for para in split_into_paragraphs(page["text"]):
            if is_garbled(para):
                continue
            if len(para) <= chunk_size:
                units.append((para, page["page"]))
            else:
                for sent in split_into_sentences(para):
                    units.append((sent, page["page"]))

    chunks = []
    current_units: list[tuple[str, int]] = []
    current_len = 0

    def flush():
        if not current_units:
            return
        text = " ".join(u[0] for u in current_units)
        chunks.append(
            {
                "chunk_id": str(uuid.uuid4()),
                "source": source,
                "page_start": current_units[0][1],
                "page_end": current_units[-1][1],
                "n_chars": len(text),
                "text": text,
            }
        )

    i = 0
    while i < len(units):
        unit_text, page_no = units[i]
        unit_len = len(unit_text)

        # 단일 문장이 chunk_size보다 큰 극단적 경우 -> 그대로 하나의 청크로 처리
        if unit_len > chunk_size:
            flush()
            current_units, current_len = [], 0
            chunks.append(
                {
                    "chunk_id": str(uuid.uuid4()),
                    "source": source,
                    "page_start": page_no,
                    "page_end": page_no,
                    "n_chars": unit_len,
                    "text": unit_text,
                }
            )
            i += 1
            continue

        if current_len + unit_len <= chunk_size:
            current_units.append((unit_text, page_no))
            current_len += unit_len
            i += 1
        else:
            flush()
            # 오버랩: 직전 청크의 뒷부분 문장들을 다음 청크 시작점으로 재사용
            overlap_units = []
            overlap_len = 0
            for u in reversed(current_units):
                if overlap_len + len(u[0]) > chunk_overlap:
                    break
                overlap_units.insert(0, u)
                overlap_len += len(u[0])
            # 짧은 유닛(<=overlap) 뒤에 긴 유닛이 오면 오버랩+현재유닛이 여전히
            # chunk_size를 넘어, i가 전진하지 못하고 같은 오버랩을 무한 flush하게 된다.
            # unit_len <= chunk_size는 위 가드로 보장되므로, 이 경우 오버랩을 버려서
            # 다음 루프에서 현재 유닛이 반드시 새 청크에 수용되도록(=i 전진) 한다.
            if overlap_len + unit_len > chunk_size:
                overlap_units, overlap_len = [], 0
            current_units = overlap_units
            current_len = overlap_len
            # i는 그대로 두고 다음 루프에서 현재 unit을 새 청크에 채움

    flush()
    return chunks


# ---------- 4. 저장 ----------

def save_jsonl(chunks: list[dict], output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_jsonl(input_path: str) -> list[dict]:
    with open(input_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------- 5. 엔트리포인트 ----------

def run(pdf_path: str, output_path: str, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[dict]:
    pages = extract_pages(pdf_path)
    source_name = Path(pdf_path).stem
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap, source=source_name)
    save_jsonl(chunks, output_path)
    print(f"[완료] 총 {len(pages)}페이지 -> {len(chunks)}개 청크 생성 -> {output_path}")
    if chunks:
        avg_chars = sum(c["n_chars"] for c in chunks) / len(chunks)
        print(f"평균 청크 길이: {avg_chars:.0f}자 (목표: {chunk_size}자)")
    return chunks
