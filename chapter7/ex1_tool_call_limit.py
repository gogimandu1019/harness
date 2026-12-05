"""연습문제 1. 툴 호출 횟수 제한

7.3의 tool_graph.py에 '툴 호출 횟수 제한'을 추가한다.

구조
  START → agent ─(조건부 엣지 route_after_agent)─┬→ tools → agent (루프)
                                                  ├→ limit_reached → END (강제 종료)
                                                  └→ END (툴 호출 없음 = 정상 종료)

  - 상태에 step_count(지금까지 실행한 툴 호출 수)를 추가한다.
  - tools 노드를 감싸서 실행한 툴 호출 수만큼 step_count를 올린다.
  - 조건부 엣지에서 "이번에 요청한 호출까지 합치면 MAX_TOOL_CALLS를 넘는가?"를 검사해
    넘으면 툴을 실행하지 않고 limit_reached 노드로 보내 강제 종료한다.

  ※ 예제처럼 LLM이 한 번에 여러 툴을 병렬로 요청할 수 있으므로
    "이미 실행한 수 + 이번에 요청한 수"로 판단해야 5회를 정확히 지킬 수 있다.
"""
from typing import Annotated, Literal

from typing_extensions import TypedDict
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()

MAX_TOOL_CALLS = 5


# 상태 정의: step_count 추가
class State(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int  # 지금까지 실행한 툴 호출 수


@tool
def calculate(expression: str) -> str:
    """수학 계산을 수행합니다. 예: 2 + 3 * 4"""
    try:
        # 주의: 실전에서는 eval 대신 안전한 파서를 사용하세요!
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"계산 오류: {e}"


@tool
def get_weather(city: str) -> str:
    """도시의 현재 날씨를 조회합니다."""
    weather = {"서울": "맑음 22도", "부산": "흐림 19도", "제주": "비 18도"}
    return weather.get(city, f"{city}의 날씨 정보 없음")


tools = [calculate, get_weather]
# parallel_tool_calls=False: 한 번에 툴 하나씩만 요청하게 해서 횟수 증가를 눈으로 따라가기 쉽게 한다.
llm = ChatAnthropic(model="claude-sonnet-5-5").bind_tools(tools, parallel_tool_calls=False)
tool_node = ToolNode(tools)


def agent_node(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


def tools_with_counter(state: State) -> dict:
    """ToolNode를 실행하고, 실행한 툴 호출 수만큼 step_count를 올린다."""
    calls = state["messages"][-1].tool_calls
    result = tool_node.invoke(state)
    new_count = state.get("step_count", 0) + len(calls)
    for c in calls:
        print(f"  [툴 실행 {new_count}/{MAX_TOOL_CALLS}] {c['name']}({c['args']})")
    return {"messages": result["messages"], "step_count": new_count}


def limit_reached(state: State) -> dict:
    """강제 종료 노드.

    마지막 AI 메시지의 tool_calls에 짝이 되는 ToolMessage를 넣어 대화 기록을 유효하게 유지하고
    (이후 같은 thread로 이어서 대화해도 API 오류가 나지 않게), 종료 안내 메시지를 남긴다.
    """
    calls = state["messages"][-1].tool_calls
    skipped = [
        ToolMessage(
            content=f"실행 거부: 툴 호출 한도({MAX_TOOL_CALLS}회) 초과",
            tool_call_id=c["id"],
            name=c["name"],
        )
        for c in calls
    ]
    notice = AIMessage(
        content=(
            f"툴 호출이 {MAX_TOOL_CALLS}회를 넘어 작업을 강제 종료했습니다. "
            f"(실행 완료 {state.get('step_count', 0)}회, 거부 {len(calls)}건: "
            + ", ".join(f"{c['name']}({c['args']})" for c in calls)
            + ")"
        )
    )
    return {"messages": skipped + [notice]}


def route_after_agent(state: State) -> Literal["tools", "limit_reached", "__end__"]:
    """tools_condition을 대신하는 조건부 엣지: 툴 호출 여부 + 횟수 제한을 함께 판단한다."""
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if not calls:
        return END
    if state.get("step_count", 0) + len(calls) > MAX_TOOL_CALLS:
        return "limit_reached"
    return "tools"


work_flow = StateGraph(State)
work_flow.add_node("agent", agent_node)
work_flow.add_node("tools", tools_with_counter)
work_flow.add_node("limit_reached", limit_reached)

work_flow.add_edge(START, "agent")
work_flow.add_conditional_edges("agent", route_after_agent)
work_flow.add_edge("tools", "agent")
work_flow.add_edge("limit_reached", END)

graph = work_flow.compile()


def run(question: str) -> None:
    print("=" * 70)
    print("질문:", question)
    result = graph.invoke({"messages": [("user", question)], "step_count": 0})
    print("최종 step_count:", result["step_count"])
    print("응답:", result["messages"][-1].text)


if __name__ == "__main__":
    # 1) 한도 안에서 끝나는 요청 (툴 2회)
    run("서울 날씨 알려주고, 15 * 24가 얼마인지 계산해줘")

    # 2) 한도를 넘기는 요청 (툴 8회 필요 → 5회 실행 후 6번째에서 강제 종료)
    run(
        "1부터 8까지 각 수의 세제곱을 calculate 툴로 하나씩 순서대로 계산해줘. "
        "암산하지 말고 반드시 한 번에 한 수씩 툴을 호출해."
    )
