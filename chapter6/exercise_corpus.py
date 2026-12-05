"""연습문제 1·3·4에서 공통으로 쓰는 문서 코퍼스와 벡터 스토어 헬퍼.

본문의 naive_rag.py 예제 문서(2개, 각 400자 남짓)는 너무 작아서
k=3이면 모든 청크가 검색되고, 청크 크기를 바꿔도 결과가 거의 같다.
그래서 비교 실험이 의미 있도록 문서 7개, 단락 길이 250~450자 정도로 코퍼스를 키웠다.
"""
import json
import os
import threading
import time

import voyageai
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = "voyage-4"
PERSIST_DIR = "./chroma_exercise_db"

CORPUS = [
    Document(page_content="""AI 에이전트 개발 가이드

에이전트는 LLM, 툴, 메모리, 하네스의 네 가지 요소로 구성됩니다. LLM은 에이전트의 두뇌 역할을 하며 다음에 무엇을 할지 결정합니다. 툴은 외부 세계와 상호작용하는 수단으로, 검색 API나 데이터베이스 조회, 파일 쓰기 같은 기능을 함수 형태로 노출합니다. 메모리는 대화 히스토리와 학습한 사실을 저장하고, 하네스는 전체 실행을 코드 레벨에서 제어합니다.

ReAct 패턴은 Thought-Action-Observation의 루프로 동작합니다. 에이전트는 먼저 현재 상황을 생각(Thought)하고, 적절한 툴을 실행(Action)한 뒤, 툴이 돌려준 결과를 관찰(Observation)합니다. 관찰 결과를 바탕으로 다시 생각하고 다음 행동을 고르는 과정을 목표를 달성할 때까지 반복합니다.

이 루프는 LLM이 스스로 종료를 판단하기 때문에, 잘못된 툴 결과가 반복되면 같은 행동을 끝없이 되풀이할 수 있습니다. 그래서 루프에는 반드시 탈출 조건이 필요합니다. 가장 흔한 방법은 max_iterations로 최대 반복 횟수를 정하는 것이며, 보통 10~15회 정도로 설정합니다. 한도에 도달하면 지금까지의 결과로 답하거나 사용자에게 실패를 알립니다.""",
             metadata={"source": "agent_guide.txt", "chapter": 1}),

    Document(page_content="""벡터 데이터베이스 활용법

벡터 DB는 텍스트를 숫자 벡터(임베딩)로 변환하여 저장합니다. 검색할 때는 질문도 같은 임베딩 모델로 벡터로 바꾼 뒤, 코사인 유사도를 사용하여 의미적으로 가까운 문서를 찾습니다. 키워드가 정확히 일치하지 않아도 의미가 비슷하면 찾아낸다는 점이 키워드 검색과 다릅니다.

ChromaDB, Pinecone, Weaviate 등이 대표적인 벡터 DB입니다. ChromaDB는 로컬 파일로 바로 시작할 수 있어 프로토타입에 적합하고, Pinecone은 완전 관리형 클라우드 서비스라 운영 부담이 적습니다. Weaviate는 벡터 검색과 키워드 검색을 함께 지원하는 하이브리드 검색 기능이 강점입니다.

임베딩 모델은 텍스트를 고차원 벡터로 변환합니다. Voyage AI의 voyage-4는 1024차원 벡터를 생성하며, 비용 효율적이면서도 대부분의 RAG 사용 사례에 충분한 성능을 제공합니다. 문서를 저장할 때와 검색할 때 반드시 같은 임베딩 모델을 써야 하며, 모델을 바꾸면 전체 문서를 다시 임베딩해야 합니다.

수백만 개의 벡터를 하나씩 비교하면 너무 느리기 때문에, 벡터 DB는 근사 최근접 이웃(ANN) 인덱스를 사용합니다. 가장 널리 쓰이는 알고리즘은 HNSW로, 벡터들을 여러 층의 그래프로 연결해 두고 위층에서 대략적인 위치를 찾은 뒤 아래층으로 내려가며 정밀하게 탐색합니다.""",
             metadata={"source": "vector_db.txt", "chapter": 5}),

    Document(page_content="""문서 청킹 전략

청킹은 긴 문서를 검색 단위인 청크로 나누는 작업입니다. 청크가 너무 크면 질문과 관계없는 내용이 함께 섞여 임베딩의 의미가 흐려지고, LLM에 전달되는 토큰도 늘어납니다. 반대로 청크가 너무 작으면 하나의 설명이 여러 청크로 쪼개져 답에 필요한 문맥이 잘려 나갑니다.

LangChain의 RecursiveCharacterTextSplitter는 단락, 줄, 단어 순서로 구분자를 시도하면서 지정한 크기 이하가 될 때까지 문서를 재귀적으로 나눕니다. 구분자 우선순위 덕분에 가능한 한 단락 경계를 지키며 자르기 때문에 일반 텍스트 문서에 가장 무난한 선택입니다.

청크 오버랩은 인접한 청크끼리 일부 내용을 겹치게 하는 설정입니다. 경계에서 문장이 잘려도 앞뒤 청크 어느 한쪽에는 온전한 문맥이 남도록 하기 위함이며, 일반적으로 청크 크기의 10~20% 정도를 오버랩으로 권장합니다. 오버랩을 너무 크게 잡으면 중복 저장으로 인덱스 크기와 비용이 늘어납니다.

마크다운이나 코드처럼 구조가 있는 문서는 제목이나 함수 단위로 자르는 구조 기반 청킹이 더 효과적입니다. 의미 기반 청킹(semantic chunking)은 문장 임베딩 간 유사도가 급격히 떨어지는 지점을 경계로 삼아, 주제가 바뀌는 곳에서 청크를 나눕니다.""",
             metadata={"source": "chunking.txt", "chapter": 6}),

    Document(page_content="""고급 RAG 기법

쿼리 리라이팅은 사용자의 질문을 검색에 더 적합한 형태로 바꾸는 기법입니다. 사용자는 "그거 어떻게 해?"처럼 대명사나 구어체로 질문하는 경우가 많은데, 이런 질문은 임베딩해도 핵심 의미가 담기지 않아 검색 품질이 떨어집니다. LLM이 대화 맥락을 참고해 대명사를 구체적 명사로 바꾸고 핵심 키워드를 보강합니다.

리랭킹은 1차 검색으로 넉넉하게 가져온 후보 문서를 더 정밀한 모델로 다시 평가해 순서를 재정렬하는 단계입니다. 벡터 검색은 빠르지만 정밀도가 떨어질 수 있어, 상위 20개 정도를 가져온 뒤 크로스 인코더나 LLM으로 관련도를 다시 매겨 최종 3~5개만 남기는 방식이 일반적입니다.

하이브리드 검색은 키워드 기반의 BM25와 의미 기반의 벡터 검색을 함께 사용합니다. 두 검색기의 점수는 척도가 달라 직접 더할 수 없기 때문에, 순위만 이용해 결과를 합치는 RRF(Reciprocal Rank Fusion)를 사용합니다. RRF는 각 문서에 1/(k + 순위) 점수를 주는데, 상수 k는 보통 60을 사용합니다.

한국어 문서에서 BM25를 쓸 때는 띄어쓰기 기준 분리 대신 형태소 분석기로 토큰화해야 합니다. "모델의"와 "모델"을 다른 단어로 취급하면 키워드 매칭이 실패하기 때문입니다. kiwipiepy 같은 형태소 분석기를 쓰면 조사를 분리해 매칭률을 높일 수 있습니다.""",
             metadata={"source": "advanced_rag.txt", "chapter": 6}),

    Document(page_content="""에이전트 메모리 설계

단기 메모리는 하나의 대화 세션 안에서 주고받은 메시지를 기억하는 것입니다. 대화가 길어지면 컨텍스트 윈도우를 넘을 수 있으므로, 오래된 메시지를 요약하거나 최근 N개만 남기는 트리밍 전략을 함께 사용합니다.

LangGraph에서는 체크포인터가 단기 메모리를 담당합니다. 그래프의 각 단계가 끝날 때마다 상태를 스냅숏으로 저장하고, 같은 thread_id로 다시 호출하면 이전 상태에서 대화를 이어 갑니다. 개발 중에는 메모리에만 저장하는 MemorySaver를 쓰고, 프로그램을 재시작해도 대화를 유지해야 하면 SqliteSaver나 PostgresSaver로 교체합니다.

장기 메모리는 여러 세션에 걸쳐 유지해야 하는 정보, 예를 들어 사용자의 선호나 과거에 확인한 사실을 저장합니다. 장기 메모리는 보통 벡터 DB나 키-값 저장소에 기록해 두었다가 필요할 때 검색해서 프롬프트에 넣습니다. 무엇을 기억할지는 에이전트가 스스로 판단하게 하거나, 대화가 끝날 때 별도 단계에서 추출합니다.""",
             metadata={"source": "memory.txt", "chapter": 4}),

    Document(page_content="""하네스와 가드레일

하네스는 LLM이 내린 결정을 실제로 실행하기 전에 코드로 검증하고 제한하는 계층입니다. 프롬프트로 "위험한 일은 하지 마"라고 지시하는 것만으로는 충분하지 않기 때문에, 툴 호출 권한과 실행 범위를 코드 레벨에서 강제합니다.

툴 권한은 최소 권한 원칙을 따릅니다. 읽기 전용 툴과 쓰기 툴을 분리하고, 파일 삭제나 결제처럼 되돌릴 수 없는 작업은 실행 전에 사람의 승인을 받는 휴먼 인 더 루프(Human-in-the-Loop) 단계를 둡니다. LangGraph에서는 interrupt 기능으로 그래프 실행을 멈추고 승인을 기다릴 수 있습니다.

비용 가드레일도 중요합니다. 에이전트 한 번 실행에 사용할 수 있는 토큰 예산이나 API 호출 횟수에 상한을 두고, 초과하면 실행을 중단합니다. 모든 툴 호출의 입력과 출력은 로그로 남겨, 문제가 생겼을 때 에이전트가 왜 그런 행동을 했는지 추적할 수 있게 합니다.""",
             metadata={"source": "harness.txt", "chapter": 3}),

    Document(page_content="""RAG 평가 방법

RAG 시스템은 검색 단계와 생성 단계를 나누어 평가합니다. 검색 단계에서는 정답 문서가 검색 결과에 포함되었는지를 보는 Hit@k와, 정답 문서가 몇 번째로 나왔는지를 반영하는 MRR(Mean Reciprocal Rank)을 주로 사용합니다. MRR은 정답이 1위면 1점, 2위면 0.5점, 3위면 0.33점처럼 순위의 역수를 평균한 값입니다.

생성 단계에서는 답변이 검색된 문서에 근거하는지를 보는 충실도(faithfulness)와, 질문에 실제로 답했는지를 보는 답변 관련성(answer relevance)을 평가합니다. 충실도가 낮으면 LLM이 문서에 없는 내용을 지어내는 환각이 발생하고 있다는 뜻입니다.

사람이 모든 답변을 채점하기는 어렵기 때문에, 강력한 LLM에게 채점 기준을 주고 점수를 매기게 하는 LLM-as-a-Judge 방식을 많이 씁니다. 다만 채점 LLM도 편향이 있으므로, 일부 샘플은 사람이 직접 검수해 채점 결과와 비교하는 것이 좋습니다. 평가 데이터셋은 질문, 정답, 정답 근거 문서를 한 세트로 최소 수십 개 이상 준비합니다.""",
             metadata={"source": "evaluation.txt", "chapter": 7}),
]


class CachedVoyageEmbeddings(Embeddings):
    """VoyageAIEmbeddings 래퍼: 쿼리 임베딩 디스크 캐시 + 레이트 리밋 재시도.

    Voyage는 결제수단을 등록하지 않으면 분당 3회(3 RPM)로 제한된다.
    같은 질문을 반복 실험할 때마다 API를 부르지 않도록 쿼리 벡터를 파일에 캐시하고,
    여러 쿼리는 embed_queries()로 한 번의 요청에 묶어 보낸다.
    """

    def __init__(self, model: str = EMBEDDING_MODEL, cache_path: str = f"{PERSIST_DIR}/query_cache.json"):
        self.inner = VoyageAIEmbeddings(model=model)
        self.cache_path = cache_path
        self.cache: dict[str, list[float]] = {}
        self.lock = threading.Lock()  # 에이전트가 툴을 병렬 호출할 때 캐시 동시 접근 방지
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                self.cache = json.load(f)

    @staticmethod
    def _with_retry(fn, *args):
        for attempt in range(6):
            try:
                return fn(*args)
            except voyageai.error.RateLimitError:
                wait = 21
                print(f"  (Voyage 레이트 리밋 - {wait}초 대기 후 재시도 {attempt + 1}/6)")
                time.sleep(wait)
        return fn(*args)

    def _save(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w") as f:
            json.dump(self.cache, f)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._with_retry(self.inner.embed_documents, texts)

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """캐시에 없는 쿼리만 모아 한 번에 임베딩한다."""
        with self.lock:
            return self._embed_queries_locked(texts)

    def _embed_queries_locked(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            client = self.inner._client
            vectors = self._with_retry(
                lambda: client.embed(missing, model=self.inner.model, input_type="query").embeddings
            )
            self.cache.update(zip(missing, vectors))
            self._save()
        return [self.cache[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]


_EMBEDDINGS: CachedVoyageEmbeddings | None = None


def get_embeddings() -> CachedVoyageEmbeddings:
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        _EMBEDDINGS = CachedVoyageEmbeddings()
    return _EMBEDDINGS


def split_corpus(chunk_size: int, chunk_overlap: int | None = None) -> list[Document]:
    """코퍼스를 지정한 크기로 청킹한다. 오버랩 기본값은 청크 크기의 12.5%."""
    if chunk_overlap is None:
        chunk_overlap = chunk_size // 8
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(CORPUS)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def get_vector_store(chunk_size: int = 512, chunk_overlap: int | None = None):
    """청크 크기별로 별도 컬렉션을 만들고, 이미 있으면 재사용한다.

    naive_rag.py처럼 실행할 때마다 add_documents를 하면 같은 청크가 중복 저장되므로
    컬렉션이 비어 있을 때만 임베딩해서 넣는다.
    """
    chunks = split_corpus(chunk_size, chunk_overlap)
    overlap = chunk_size // 8 if chunk_overlap is None else chunk_overlap
    store = Chroma(
        collection_name=f"exercise_c{chunk_size}_o{overlap}",
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},  # relevance = 1 - 코사인 거리
    )
    if store._collection.count() != len(chunks):
        if store._collection.count():
            store.reset_collection()
        store.add_documents(chunks, ids=[f"c{chunk_size}-{c.metadata['chunk_id']}" for c in chunks])
    return store, chunks
