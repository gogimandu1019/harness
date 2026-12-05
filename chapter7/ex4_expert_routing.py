"""연습문제 4. 분류 → 분야별 전문가 노드

extended_state.py는 분류 결과를 문자열로 프롬프트에 끼워 넣어 노드 하나(respond)가 모든 분야를 처리했다.
여기서는 tech / business / general 전문가를 각각 별도 노드로 만들고, 노드마다 다른 시스템 프롬프트를 준다.

구조
  START → classify ─(조건부 엣지 route_by_category)─┬→ tech_expert     ─┐
                                                     ├→ business_expert ─┼→ END
                                                     └→ general_expert  ─┘

  - 분류는 with_structured_output + Literal로 받아 "tech." "Tech" 같은 흔들리는 출력이 나오지 않게 한다.
  - 전문가 노드는 make_expert() 팩토리로 만들어 시스템 프롬프트만 다르게 한다.
"""
from typing import Annotated, Literal, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

Category = Literal["tech", "business", "general"]


class ExtendedState(TypedDict):
    messages: Annotated[list, add_messages]
    classification: str
    step: int


class Classification(BaseModel):
    category: Category = Field(
        description="tech: 소프트웨어·IT·과학기술, business: 경영·마케팅·재무·창업, general: 그 밖의 일상·교양"
    )


classifier = ChatAnthropic(model="claude-haiku-5-5").with_structured_output(Classification)
llm = ChatAnthropic(model="claude-sonnet-5-5")

SYSTEM_PROMPTS: dict[str, str] = {
    "tech": """너는 10년 차 시니어 소프트웨어 엔지니어다.
- 정확한 기술 용어를 쓰되 처음 나오는 용어는 한 줄로 풀어 준다.
- 가능하면 짧은 코드 예시나 명령어를 하나 넣는다.
- 장단점과 주의할 점(트레이드오프)을 꼭 짚는다.""",
    "business": """너는 스타트업과 대기업을 모두 겪은 경영 컨설턴트다.
- 결론을 먼저 말하고, 근거를 숫자·지표 중심으로 댄다.
- 실행 가능한 다음 단계 2~3개를 제시한다.
- 리스크와 비용을 함께 언급한다.""",
    "general": """너는 친절한 교양 해설가다.
- 전문 용어 없이 쉬운 말로, 일상 비유를 하나 들어 설명한다.
- 짧고 따뜻한 말투로 답한다.""",
}


def classify(state: ExtendedState) -> dict:
    question = state["messages"][-1].content
    result = classifier.invoke(f"다음 질문을 분류해: {question}")
    return {"classification": result.category, "step": state.get("step", 0) + 1}


def route_by_category(state: ExtendedState) -> str:
    return f"{state['classification']}_expert"


def make_expert(category: str):
    """분야별 시스템 프롬프트를 가진 전문가 노드를 만든다."""
    system = SystemMessage(SYSTEM_PROMPTS[category])

    def expert(state: ExtendedState) -> dict:
        res = llm.invoke([system] + state["messages"])
        return {"messages": [res], "step": state["step"] + 1}

    expert.__name__ = f"{category}_expert"
    return expert


work_flow = StateGraph(ExtendedState)
work_flow.add_node("classify", classify)
for cat in SYSTEM_PROMPTS:
    work_flow.add_node(f"{cat}_expert", make_expert(cat))
    work_flow.add_edge(f"{cat}_expert", END)

work_flow.add_edge(START, "classify")
work_flow.add_conditional_edges(
    "classify",
    route_by_category,
    {f"{cat}_expert": f"{cat}_expert" for cat in SYSTEM_PROMPTS},
)
graph = work_flow.compile()


if __name__ == "__main__":
    questions = [
        "LangGraph가 뭐야?",
        "B2B SaaS 초기 가격 정책은 어떻게 정하는 게 좋아?",
        "겨울에 손이 자주 트는 이유가 뭐야?",
    ]
    for q in questions:
        result = graph.invoke({"messages": [("user", q)]})
        print("=" * 70)
        print("질문:", q)
        print("분류:", result["classification"], "→ 노드:", route_by_category(result))
        print("단계:", result["step"])
        print("응답:", result["messages"][-1].text[:400])
