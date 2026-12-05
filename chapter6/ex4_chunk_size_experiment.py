"""연습문제 4. 청크 크기(256 / 512 / 1024)별 검색 품질 비교 실험

실험 설계
  - 통제 변수: 같은 코퍼스(exercise_corpus.CORPUS), 같은 임베딩 모델(voyage-4),
              같은 질문 세트, 같은 top-k(3), 오버랩 = 청크 크기의 12.5%
  - 독립 변수: chunk_size ∈ {256, 512, 1024}
  - 평가 세트: 질문 + 정답 키워드 + 참고 답안 (14문항)
      * 단일 사실형: 한 문장 안에 답이 있는 질문
      * 다중 사실형(★): 답이 같은 문서의 서로 다른 단락에 흩어져 있는 질문

측정 지표 (검색 단계)
  - Hit@1 / Hit@3 : 정답 키워드를 "모두" 포함한 청크가 1위 / 상위 3개 안에 있는 비율
  - MRR           : 위 조건을 만족하는 첫 청크 순위의 역수 평균
  - KW-Recall@3   : 상위 3개 청크를 합쳤을 때 정답 키워드가 몇 % 들어 있는지
                    (청크가 쪼개져도 여러 청크로 나눠 가져오면 점수를 받는다)
  - 컨텍스트 길이  : LLM에 넘기는 top-3 청크 글자 수 평균 (= 비용)

측정 지표 (생성 단계, --judge 옵션)
  - 답변 정확도    : top-3 청크로 답변을 생성하고, 참고 답안과 비교해 LLM이 정답 여부 판정

실행:
  python ex4_chunk_size_experiment.py            # 검색 지표만 (LLM 호출 없음)
  python ex4_chunk_size_experiment.py --judge    # 답변 정확도까지 (LLM 호출 84회)
"""
import argparse

from langchain_anthropic import ChatAnthropic

from exercise_corpus import get_embeddings, get_vector_store

CHUNK_SIZES = [256, 512, 1024]
TOP_K = 3

# (질문, 정답 키워드들, 참고 답안, 다중 사실형 여부)
EVAL_SET = [
    ("에이전트의 네 가지 구성 요소는?", ["LLM", "툴", "메모리", "하네스"],
     "LLM, 툴, 메모리, 하네스", False),
    ("max_iterations는 보통 몇 회로 설정하나요?", ["max_iterations", "10~15회"],
     "10~15회", False),
    ("voyage-4는 몇 차원 벡터를 생성하나요?", ["1024차원"], "1024차원", False),
    ("HNSW는 어떤 방식으로 벡터를 탐색하나요?", ["HNSW", "여러 층의 그래프"],
     "벡터를 여러 층의 그래프로 연결하고 위층에서 대략적 위치를 찾은 뒤 아래층으로 내려가며 정밀 탐색", False),
    ("청크 오버랩은 청크 크기의 몇 % 정도가 권장되나요?", ["10~20%"], "10~20%", False),
    ("의미 기반 청킹은 어디에서 청크를 나누나요?", ["유사도가 급격히 떨어지는 지점"],
     "문장 임베딩 간 유사도가 급격히 떨어지는 지점(주제가 바뀌는 곳)", False),
    ("RRF의 상수 k는 보통 몇을 쓰나요?", ["1/(k + 순위)", "60을"], "60", False),
    ("리랭킹은 후보를 몇 개 가져와서 최종 몇 개를 남기나요?", ["상위 20개", "3~5개"],
     "상위 20개 정도를 가져와 최종 3~5개를 남긴다", False),
    ("프로그램을 재시작해도 대화를 유지하려면 어떤 체크포인터를 쓰나요?", ["SqliteSaver", "PostgresSaver"],
     "SqliteSaver나 PostgresSaver", False),
    ("되돌릴 수 없는 작업 전에 사람 승인을 받으려면 LangGraph의 어떤 기능을 쓰나요?",
     ["Human-in-the-Loop", "interrupt"], "Human-in-the-Loop 단계를 두고 interrupt 기능으로 실행을 멈춘다", False),
    ("MRR에서 정답이 2위면 몇 점인가요?", ["0.5점"], "0.5점", False),
    ("ChromaDB와 Pinecone은 각각 어떤 상황에 적합한가요?", ["프로토타입", "완전 관리형"],
     "ChromaDB는 로컬에서 바로 시작할 수 있어 프로토타입에, Pinecone은 완전 관리형 클라우드라 운영 부담을 줄일 때", False),
    ("ReAct 패턴의 세 단계는 무엇이고, 루프가 끝나지 않는 문제는 어떻게 막나요?",
     ["Thought", "Observation", "max_iterations"],
     "Thought-Action-Observation 루프이며, max_iterations로 최대 반복 횟수를 정해 탈출 조건을 둔다", True),
    ("하이브리드 검색에서 RRF가 필요한 이유와, 한국어 BM25에 형태소 분석기가 필요한 이유는?",
     ["척도가 달라", "조사를 분리"],
     "BM25와 벡터 점수는 척도가 달라 직접 더할 수 없어 순위 기반 RRF를 쓰고, 한국어는 조사를 분리해야 키워드 매칭이 되기 때문", True),
]


def evaluate_retrieval(store, query_vectors):
    rows = []
    for (question, keywords, _, multi), vec in zip(EVAL_SET, query_vectors):
        results = store.similarity_search_by_vector_with_relevance_scores(vec, k=TOP_K)
        docs = [d for d, _ in results]
        rank = next((i + 1 for i, d in enumerate(docs)
                     if all(kw in d.page_content for kw in keywords)), None)
        joined = " ".join(d.page_content for d in docs)
        rows.append({
            "question": question,
            "multi": multi,
            "rank": rank,
            "kw_recall": sum(kw in joined for kw in keywords) / len(keywords),
            "ctx_len": len(joined),
            "docs": docs,
        })
    return rows


JUDGE_SCHEMA = {
    "title": "Judgement",
    "type": "object",
    "properties": {
        "correct": {"type": "boolean", "description": "답변이 참고 답안의 핵심 내용을 빠짐없이 담고 있으면 true"},
        "reason": {"type": "string"},
    },
    "required": ["correct", "reason"],
}


def evaluate_answers(rows, generator, judge):
    for row, (question, _, reference, _) in zip(rows, EVAL_SET):
        context = "\n\n---\n\n".join(d.page_content for d in row["docs"])
        answer = generator.invoke(
            f"다음 문서만 참고해 질문에 2~3문장으로 답하세요. 문서에 없으면 '모름'이라고 답하세요.\n\n"
            f"{context}\n\n질문: {question}"
        ).text
        verdict = judge.invoke(
            f"질문: {question}\n참고 답안: {reference}\n모델 답변: {answer}\n\n"
            "모델 답변이 참고 답안의 핵심 내용을 빠짐없이 맞게 담고 있는지 판정하세요."
        )
        row["correct"] = verdict["correct"]


def summarize(rows):
    n = len(rows)
    out = {
        "Hit@1": sum(r["rank"] == 1 for r in rows) / n,
        f"Hit@{TOP_K}": sum(r["rank"] is not None for r in rows) / n,
        "MRR": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        f"KW-Recall@{TOP_K}": sum(r["kw_recall"] for r in rows) / n,
        "컨텍스트(자)": sum(r["ctx_len"] for r in rows) / n,
    }
    if "correct" in rows[0]:
        out["답변 정확도"] = sum(r["correct"] for r in rows) / n
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", action="store_true", help="LLM으로 답변 정확도까지 측정")
    args = parser.parse_args()

    # 질문 14개를 한 번의 API 호출로 임베딩해서 세 청크 크기에 똑같이 재사용한다
    query_vectors = get_embeddings().embed_queries([q for q, *_ in EVAL_SET])

    if args.judge:
        generator = ChatAnthropic(model="claude-sonnet-5-5")
        judge = ChatAnthropic(model="claude-haiku-5-5").with_structured_output(JUDGE_SCHEMA)

    results = {}
    for size in CHUNK_SIZES:
        store, chunks = get_vector_store(chunk_size=size)
        avg_len = sum(len(c.page_content) for c in chunks) / len(chunks)
        print(f"chunk_size={size:>4}: 청크 {len(chunks):>2}개, 평균 {avg_len:.0f}자")
        rows = evaluate_retrieval(store, query_vectors)
        if args.judge:
            evaluate_answers(rows, generator, judge)
        results[size] = rows

    # ── 질문별 결과 ──
    print("\n질문별 정답 청크 순위 (전체 키워드를 한 청크에 담은 첫 순위, '-' = top-3에 없음)"
          "  /  KW-Recall")
    header = "".join(f"{s:>14}" for s in CHUNK_SIZES)
    print(f"{'질문':<44}{header}")
    for i, (question, *_ , multi) in enumerate(EVAL_SET):
        label = ("★" if multi else " ") + question[:40]
        cells = ""
        for size in CHUNK_SIZES:
            r = results[size][i]
            mark = ("O" if r["correct"] else "X") if "correct" in r else ""
            cells += f"{(str(r['rank']) if r['rank'] else '-'):>6} {r['kw_recall']:>4.0%}{mark:>3}"
        print(f"{label:<44}{cells}")

    # ── 청크 크기별 요약 ──
    print("\n" + "=" * 70)
    summaries = {s: summarize(results[s]) for s in CHUNK_SIZES}
    metrics = list(summaries[CHUNK_SIZES[0]].keys())
    print(f"{'지표':<16}" + "".join(f"{s:>12}" for s in CHUNK_SIZES))
    for m in metrics:
        vals = "".join(
            f"{summaries[s][m]:>12.0f}" if m == "컨텍스트(자)" else f"{summaries[s][m]:>12.3f}"
            for s in CHUNK_SIZES
        )
        print(f"{m:<16}{vals}")

    # 다중 사실형만 따로
    print("\n[다중 사실형(★)만]")
    for s in CHUNK_SIZES:
        multi_rows = [r for r in results[s] if r["multi"]]
        sm = summarize(multi_rows)
        print(f"  chunk_size={s:>4}: Hit@{TOP_K} {sm[f'Hit@{TOP_K}']:.2f}, "
              f"KW-Recall@{TOP_K} {sm[f'KW-Recall@{TOP_K}']:.2f}")


if __name__ == "__main__":
    main()
