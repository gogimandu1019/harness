"""연습문제 3. 에이전틱 RAG + 웹 검색 폴백

구조
  1) search_docs: 벡터 DB 검색. 유사도가 임계값(RELEVANCE_THRESHOLD) 미만인 결과는 버리고,
     하나도 남지 않으면 "NO_RELEVANT_DOCS" 신호를 돌려준다.
  2) web_search: DuckDuckGo 웹 검색(ddgs, API 키 불필요).
     하네스 규칙: 현재 질문에서 search_docs를 한 번도 호출하지 않았다면 실행을 거부한다.
     → 프롬프트 지시만 믿지 않고, "벡터 DB 먼저 → 없으면 웹" 순서를 코드로 강제한다.
  3) 답변에는 근거가 내부 문서인지 웹인지 출처를 표시한다.

※ 웹 검색 엔진이 봇 요청을 막아 간헐적으로 결과가 비는 경우가 있어 2회까지 재시도한다.
  운영 환경이라면 Tavily(langchain-tavily, API 키 필요) 같은 검색 API를 권장한다.
"""
import time

from ddgs import DDGS
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

from exercise_corpus import get_vector_store

RELEVANCE_THRESHOLD = 0.45  # 1 - 코사인 거리. ex1 실행 결과 기준: 정답 청크 0.5~0.7, 무관 청크 0.2~0.4

vector_store, _ = get_vector_store(chunk_size=512)

# 하네스 상태: 현재 질문에서 벡터 DB 검색을 했는지
harness_state = {"docs_searched": False}


@tool
def search_docs(query: str) -> str:
    """내부 기술 문서(에이전트, RAG, 벡터 DB, 청킹, 메모리, 하네스, 평가) 벡터 DB에서 검색한다.
    항상 웹 검색보다 먼저 사용한다. 질문을 검색에 적합한 키워드 문장으로 바꿔서 넣는다."""
    harness_state["docs_searched"] = True
    results = vector_store.similarity_search_with_relevance_scores(query, k=3)
    relevant = [(d, s) for d, s in results if s >= RELEVANCE_THRESHOLD]
    if not relevant:
        best = max((s for _, s in results), default=0.0)
        return (f"NO_RELEVANT_DOCS: 벡터 DB에 관련 문서가 없습니다 "
                f"(최고 유사도 {best:.3f} < 임계값 {RELEVANCE_THRESHOLD}). "
                "다른 키워드로 한 번 더 찾아보거나 web_search로 폴백하세요.")
    return "\n\n".join(
        f"[내부문서 {i + 1}] (출처: {d.metadata['source']}, 유사도 {s:.3f})\n{d.page_content}"
        for i, (d, s) in enumerate(relevant)
    )


@tool
def web_search(query: str) -> str:
    """인터넷에서 최신 정보나 내부 문서에 없는 정보를 검색한다.
    search_docs로 답을 찾지 못했을 때만 사용한다."""
    if not harness_state["docs_searched"]:
        return "REJECTED: 웹 검색 전에 먼저 search_docs로 내부 문서를 검색해야 합니다."
    for attempt in range(2):
        try:
            results = DDGS(timeout=20).text(query, max_results=5)
            return "\n\n".join(
                f"[웹 {i + 1}] {r['title']}\nURL: {r['href']}\n{r['body']}"
                for i, r in enumerate(results)
            )
        except Exception as e:  # 검색 엔진 차단·결과 없음
            last_error = e
            time.sleep(2)
    return f"WEB_SEARCH_FAILED: {last_error}. 키워드를 바꿔 다시 시도하거나 모른다고 답하세요."


SYSTEM_PROMPT = """당신은 기술 문서 기반 질의응답 에이전트입니다.
규칙:
1. 반드시 search_docs로 내부 문서를 먼저 검색합니다. 필요하면 키워드를 바꿔 한 번 더 검색합니다.
2. search_docs가 NO_RELEVANT_DOCS를 돌려주거나, 검색된 문서에 질문의 답이 없을 때만 web_search를 사용합니다.
3. 질문이 여러 부분으로 되어 있으면, 내부 문서로 답할 수 있는 부분과 웹이 필요한 부분을 나눠 처리합니다.
4. 답변의 각 내용 뒤에 출처를 표시합니다: (내부문서: 파일명) 또는 (웹: URL)
5. 내부 문서와 웹 어디에서도 찾지 못하면 모른다고 답합니다. 추측해서 지어내지 않습니다."""

agent = create_agent(
    ChatAnthropic(model="claude-sonnet-5-5"),
    [search_docs, web_search],
    checkpointer=MemorySaver(),
    system_prompt=SYSTEM_PROMPT,
)


def ask(question: str, thread_id: str):
    harness_state["docs_searched"] = False  # 질문마다 하네스 상태 초기화
    result = agent.invoke(
        {"messages": [("user", question)]},
        config={"configurable": {"thread_id": thread_id}},
    )

    print("=" * 90)
    print(f"질문: {question}")
    print("툴 호출 순서:")
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            print(f"  → {call['name']}({call['args'].get('query')!r})")
        if msg.type == "tool":
            print(f"     ↳ {msg.content.splitlines()[0][:90]}")
    print(f"\n답변:\n{result['messages'][-1].text}\n")


if __name__ == "__main__":
    # 1) 내부 문서로 충분히 답할 수 있는 질문 → search_docs만 사용
    ask("ReAct 루프의 탈출 조건은 어떻게 설정해?", "q1")
    # 2) 내부 문서에 없는 최신 정보 → search_docs 실패 후 web_search로 폴백
    ask("LangGraph의 최신 릴리스 버전은 뭐야?", "q2")
    # 3) 혼합: 앞부분은 내부 문서, 뒷부분(논문 저자)은 웹
    ask("RRF에서 상수 k는 보통 몇을 써? 그리고 RRF를 처음 제안한 논문의 저자는 누구야?", "q3")
