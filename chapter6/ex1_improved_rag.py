"""연습문제 1. 나이브 RAG + 쿼리 리라이팅 = 개선된 RAG

- naive_rag():    질문을 그대로 임베딩해서 검색
- improved_rag(): LLM으로 질문을 검색용 쿼리로 리라이팅한 뒤 검색
- compare_retrieval(): 같은 질문에 대해 리라이팅 전후 검색 결과(순위·유사도)를 나란히 출력

정답 청크는 "그 질문의 답을 담은 핵심 키워드"가 들어 있는 청크로 판정한다.
"""
from langchain_anthropic import ChatAnthropic
from exercise_corpus import get_vector_store, get_embeddings

TOP_K = 3

vector_store, chunks = get_vector_store(chunk_size=512)
print(f"코퍼스 청크 {len(chunks)}개 로드 (chunk_size=512)\n")

llm = ChatAnthropic(model="claude-sonnet-5-5")


def rewrite_query(question: str, chat_history: str = "") -> str:
    """query_rewrite.py의 프롬프트를 확장: 대명사 해소 + 전문 용어로 치환."""
    prompt = f"""당신은 검색 쿼리 최적화 전문가입니다.
사용자의 질문을 기술 문서 벡터 DB 검색에 최적화된 형태로 바꿔주세요.

규칙:
1. 대명사(그거, 이거, 저번 거)는 대화 맥락을 보고 구체적 명사로 교체
2. 구어체·비유 표현은 문서에 쓰였을 법한 기술 용어로 바꾼다
   (예: "검색 결과 순서 다시 매기기" → "리랭킹")
3. 핵심 키워드를 포함한 한 문장으로 작성
4. 설명 없이 최적화된 쿼리만 출력

대화 맥락: {chat_history or "(없음)"}
원래 질문: {question}
최적화된 검색 쿼리:"""
    return llm.invoke(prompt).text.strip()


def retrieve(query: str):
    """(Document, relevance) 리스트. relevance는 1 - 코사인 거리."""
    return vector_store.similarity_search_with_relevance_scores(query, k=TOP_K)


def generate(question: str, docs) -> str:
    context = "\n\n---\n\n".join(doc.page_content for doc, _ in docs)
    prompt = f"""다음 문서를 참고하여 질문에 답하세요.
답변할 수 없는 내용이면 "문서에서 해당 정보를 찾을 수 없습니다"라고 하세요.

참고 문서:
{context}

질문: {question}"""
    return llm.invoke(prompt).text


def naive_rag(question: str) -> str:
    return generate(question, retrieve(question))


def improved_rag(question: str, chat_history: str = "") -> str:
    """개선된 RAG: 리라이팅 → 검색 → 생성. 생성에는 원래 질문을 쓴다."""
    search_query = rewrite_query(question, chat_history)
    return generate(question, retrieve(search_query))


# ── 리라이팅 전후 검색 결과 비교 ─────────────────────────────

def gold_rank(results, keyword: str):
    """정답 키워드를 포함한 청크가 몇 위에 나왔는지 (없으면 None)."""
    for rank, (doc, _) in enumerate(results, start=1):
        if keyword in doc.page_content:
            return rank
    return None


def show(results, keyword: str):
    for rank, (doc, score) in enumerate(results, start=1):
        mark = "★" if keyword in doc.page_content else " "
        preview = doc.page_content.replace("\n", " ")[:60]
        print(f"   {mark} {rank}위 [{score:.3f}] ({doc.metadata['source']}) {preview}...")


# (질문, 대화 맥락, 정답 키워드)
TEST_CASES = [
    ("그거 무한루프 안 돌게 하려면 어떻게 해?",
     "사용자: ReAct 패턴에 대해 설명해줘\nAI: ReAct는 Thought-Action-Observation 루프로 동작합니다.",
     "max_iterations"),
    ("검색해 온 결과 순서를 한 번 더 똑똑하게 매기는 거 뭐였지?", "", "크로스 인코더"),
    ("프로그램 껐다 켜도 이전 대화 이어가려면?", "", "SqliteSaver"),
    ("문서 자를 때 앞뒤로 조금씩 겹치게 하는 거, 얼마나 겹치는 게 좋아?", "", "10~20%"),
    ("두 검색 방식 점수 합칠 때 쓰는 그 숫자 몇이야?",
     "사용자: BM25랑 벡터 검색을 같이 쓰는 방법 알려줘\nAI: 하이브리드 검색이라고 합니다.",
     "60을"),
    # 대명사만 남은 질문: 원문만으로는 무엇을 묻는지 임베딩에 거의 담기지 않는다
    ("그건 보통 몇 차원이야?",
     "사용자: RAG에 쓸 임베딩 모델 뭐가 좋아?\nAI: Voyage AI의 voyage-4가 비용 대비 성능이 좋습니다.",
     "1024차원"),
    ("그럼 실행 도중에 멈추고 기다리게 하려면?",
     "사용자: 결제나 파일 삭제 같은 위험한 툴은 어떻게 다뤄?\nAI: 실행 전에 사람의 승인을 받도록 합니다.",
     "interrupt"),
]


def compare_retrieval():
    # 1) 리라이팅을 먼저 모두 끝내고 2) 원래 질문 + 리라이팅 쿼리를 한 번에 임베딩한다.
    #    (Voyage 무료 한도 3 RPM 대응. 이후 retrieve()는 캐시된 벡터를 쓴다.)
    rewrites = [rewrite_query(q, h) for q, h, _ in TEST_CASES]
    get_embeddings().embed_queries([q for q, _, _ in TEST_CASES] + rewrites)

    summary = []
    for (question, history, keyword), rewritten in zip(TEST_CASES, rewrites):
        before = retrieve(question)
        after = retrieve(rewritten)

        print("=" * 90)
        print(f"원래 질문 : {question}")
        print(f"리라이팅  : {rewritten}")
        print(f"정답 키워드: '{keyword}'")
        print(" [리라이팅 전]")
        show(before, keyword)
        print(" [리라이팅 후]")
        show(after, keyword)
        summary.append((question, gold_rank(before, keyword), gold_rank(after, keyword),
                        before[0][1] - before[1][1], after[0][1] - after[1][1]))

    print("\n" + "=" * 90)
    print("요약: 정답 청크 순위(없으면 '-'), margin = 1위와 2위의 유사도 차이(클수록 확신 있게 구분)")
    print(f"{'질문':<40} {'전':>4} {'후':>4} {'margin 전':>10} {'margin 후':>10}")
    for q, b, a, sb, sa in summary:
        fmt = lambda r: str(r) if r else "-"
        print(f"{q[:38]:<40} {fmt(b):>4} {fmt(a):>4} {sb:>10.3f} {sa:>10.3f}")

    def mrr(ranks):
        return sum(1 / r for r in ranks if r) / len(ranks)

    print(f"\nHit@{TOP_K}: 전 {sum(1 for s in summary if s[1])}/{len(summary)}"
          f"  →  후 {sum(1 for s in summary if s[2])}/{len(summary)}")
    print(f"MRR    : 전 {mrr([s[1] for s in summary]):.3f}  →  후 {mrr([s[2] for s in summary]):.3f}")


if __name__ == "__main__":
    compare_retrieval()

    # 답변까지 비교: 리라이팅 전에는 정답 청크가 2위로 밀렸던 대명사 질문
    question, history, _ = TEST_CASES[-1]
    print("\n" + "=" * 90)
    print(f"[답변 비교] {question}")
    print(f"\n--- 나이브 RAG ---\n{naive_rag(question)}")
    print(f"\n--- 개선된 RAG ---\n{improved_rag(question, history)}")
