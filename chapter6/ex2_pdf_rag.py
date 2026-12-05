"""연습문제 2. PDF 파일을 로드하는 RAG

라이브러리: pypdf (순수 파이썬, 별도 시스템 의존성 없음)
  - langchain_community의 PyPDFLoader도 내부적으로 pypdf를 쓴다.
    여기서는 페이지 번호 메타데이터와 텍스트 정리를 직접 다루기 위해 pypdf를 바로 사용했다.

사용 예:
  python ex2_pdf_rag.py      # 인자 없이 실행하면 아래 DEFAULT_* 값(PDF·페이지·질문)을 사용
  python ex2_pdf_rag.py ~/Downloads/2023_경제금융용어\\ 700선-게시\\(저용량\\).pdf \\
      --pages 20-40 -q "가계부채비율이란?" -q "경기종합지수는 어떻게 구성되나요?"

동작:
  1) PDF → 페이지별 Document (metadata: source, page)
  2) 청킹 (RecursiveCharacterTextSplitter)
  3) Chroma 저장 (파일 내용·페이지 범위·청크 크기가 같으면 기존 컬렉션 재사용)
  4) 검색 → 페이지 번호를 붙여 근거와 함께 답변
"""
import argparse
import hashlib
import re
from pathlib import Path

from importlib import import_module

try:
    PdfReader = import_module("pypdf").PdfReader
except ModuleNotFoundError:
    try:
        PdfReader = import_module("PyPDF2").PdfReader
    except ModuleNotFoundError as exc:
        raise ImportError("PDF reading requires pypdf; install it with `pip install pypdf`.") from exc
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

# 레이트 리밋 재시도 + 쿼리 캐시가 들어 있는 임베딩 래퍼 (exercise_corpus.py)
from exercise_corpus import get_embeddings

load_dotenv()

PERSIST_DIR = "./chroma_pdf_db"

# 인자 없이 실행했을 때(VS Code ▶ 버튼 등) 쓰는 기본값
DEFAULT_PDF = Path.home() / "Downloads" / "2023_경제금융용어 700선-게시(저용량).pdf"
DEFAULT_PAGES = "21-35"
DEFAULT_QUESTIONS = [
    "가산금리는 신용도에 따라 어떻게 달라지나요?",
    "ICO와 IPO의 차이는 뭐야?",
    "양적완화가 뭐야?",  # 21~35쪽 범위 밖 → "찾을 수 없음"이 나와야 정상
]
EMBED_BATCH = 12  # Voyage 무료 한도(10K TPM)를 넘지 않도록 작은 배치로 나눠 넣는다


def parse_pages(spec: str | None, total: int) -> range:
    """'20-40' → range(19, 40) (0-based). 없으면 전체."""
    if not spec:
        return range(total)
    start, _, end = spec.partition("-")
    return range(int(start) - 1, min(int(end or start), total))


def join_wrapped_lines(text: str, min_body_len: int = 30) -> str:
    """PDF 줄바꿈을 정리한다.

    pypdf는 PDF의 시각적 줄바꿈을 그대로 '\n'으로 돌려준다. 이 PDF에서는
      - 단어 경계에서 줄이 바뀌면 줄 끝에 공백이 남고  ('스프레드, ' + 'spread)라고')
      - 단어 중간에서 바뀌면 공백이 없다            ('가산금' + '리 또는')
    그대로 두면 LLM이 '가 산금리'처럼 단어를 띄어 쓰므로, 본문 줄은 다음 줄과 잇는다.
    제목·쪽 번호처럼 짧은 줄은 문단 경계로 보고 줄바꿈을 유지한다.
    """
    lines = text.split("\n")
    out = []
    for i, line in enumerate(lines):
        out.append(line)
        if i == len(lines) - 1:
            break
        if len(line.rstrip()) < min_body_len:
            out.append("\n")   # 짧은 줄(제목, 문단 마지막 줄): 줄바꿈 유지
        # 본문 줄: 끝에 공백이 있으면 그 공백으로, 없으면(단어 중간) 바로 이어 붙인다
    return "".join(out)


def load_pdf(path: Path, pages: range) -> list[Document]:
    reader = PdfReader(path)
    docs = []
    for i in pages:
        text = join_wrapped_lines(reader.pages[i].extract_text() or "")
        text = re.sub(r"[ \t]+", " ", text)          # 연속 공백 정리
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) < 30:                            # 빈 페이지·이미지 전용 페이지 건너뜀
            continue
        docs.append(Document(page_content=text,
                             metadata={"source": path.name, "page": i + 1}))
    return docs


def build_store(path: Path, pages: range, chunk_size: int) -> Chroma:
    digest = hashlib.md5(path.read_bytes()).hexdigest()[:10]
    # v2: 줄바꿈 정리(join_wrapped_lines) 적용 후 텍스트. 버전이 바뀌면 새로 임베딩한다
    name = f"pdf_v2_{digest}_p{pages.start + 1}-{pages.stop}_c{chunk_size}"
    store = Chroma(
        collection_name=name,
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
    if store._collection.count() > 0:
        print(f"기존 컬렉션 재사용: {name} ({store._collection.count()}개 청크)")
        return store

    pages_docs = load_pdf(path, pages)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_size // 8,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages_docs)
    print(f"PDF {path.name}: {len(pages_docs)}페이지 → 청크 {len(chunks)}개, 임베딩 중...")

    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start:start + EMBED_BATCH]
        store.add_documents(batch, ids=[f"{name}-{start + j}" for j in range(len(batch))])
        print(f"  {min(start + EMBED_BATCH, len(chunks))}/{len(chunks)}")
    return store


def answer(store: Chroma, llm: ChatAnthropic, question: str, k: int = 4) -> str:
    results = store.similarity_search_with_relevance_scores(question, k=k)
    print(f"\n질문: {question}")
    for doc, score in results:
        preview = doc.page_content.replace("\n", " ")[:70]
        print(f"  - p.{doc.metadata['page']} [{score:.3f}] {preview}...")

    context = "\n\n---\n\n".join(
        f"[p.{doc.metadata['page']}]\n{doc.page_content}" for doc, _ in results
    )
    prompt = f"""다음은 PDF 문서에서 검색한 내용입니다. 각 조각 앞의 [p.N]은 페이지 번호입니다.
이 내용만 근거로 질문에 답하고, 근거로 쓴 페이지를 (p.N) 형식으로 표시하세요.
문서에 없으면 "문서에서 해당 정보를 찾을 수 없습니다"라고 답하세요.

{context}

질문: {question}"""
    return llm.invoke(prompt).text


def main():
    parser = argparse.ArgumentParser(description="PDF RAG")
    parser.add_argument("pdf", type=Path, nargs="?", default=None,
                        help=f"PDF 경로 (생략하면 {DEFAULT_PDF.name})")
    parser.add_argument("--pages", help="페이지 범위 (예: 20-40, 1부터 시작)")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("-q", "--question", action="append",
                        help="질문 (여러 번 지정 가능, 생략하면 기본 질문 3개)")
    args = parser.parse_args()

    if args.pdf is None:
        args.pdf = DEFAULT_PDF
        args.pages = args.pages or DEFAULT_PAGES
        print(f"PDF 경로를 지정하지 않아 기본 PDF를 사용합니다: {DEFAULT_PDF}")
    if not args.pdf.expanduser().exists():
        parser.error(f"PDF 파일이 없습니다: {args.pdf}")
    args.question = args.question or DEFAULT_QUESTIONS

    total = len(PdfReader(args.pdf.expanduser()).pages)
    pages = parse_pages(args.pages, total)
    print(f"전체 {total}페이지 중 {pages.start + 1}~{pages.stop}페이지 사용")

    store = build_store(args.pdf.expanduser(), pages, args.chunk_size)
    get_embeddings().embed_queries(args.question)  # 질문들을 한 번의 API 호출로 미리 임베딩
    llm = ChatAnthropic(model="claude-sonnet-5-5")
    for q in args.question:
        print(f"답변:\n{answer(store, llm, q)}")


if __name__ == "__main__":
    main()
