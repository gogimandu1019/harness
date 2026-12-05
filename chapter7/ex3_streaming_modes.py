"""연습문제 3. 스트리밍 모드 비교 (updates / values / messages)

streaming_tool.py의 agent ↔ tools 그래프에 같은 질문을 넣고, 세 가지 stream_mode로 각각 돌려
출력이 어떻게 다른지 비교한다. 마지막에 세 모드를 한 번에 쓰는 방법(stream_mode=[...])도 보여준다.

  updates  : 노드가 끝날 때마다 "그 노드가 바꾼 부분"만 나온다. {노드이름: 반환값}
             → 어떤 노드가 무엇을 했는지 추적(로그·디버깅)할 때 좋다.
  values   : 노드가 끝날 때마다 "전체 상태"가 나온다. 입력 직후 상태도 한 번 나온다.
             → 매 단계의 전체 스냅샷이 필요할 때. 메시지가 쌓일수록 출력이 커진다.
  messages : LLM이 생성하는 토큰 조각(chunk)이 실시간으로 나온다. (chunk, metadata) 튜플
             → 채팅 UI에서 글자가 타이핑되듯 보여줄 때. metadata로 어느 노드에서 나왔는지 안다.
"""
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def add(a: int, b: int) -> int:
    """두 수를 더합니다."""
    return a + b


tools = [add]
llm = ChatAnthropic(
    model="claude-sonnet-5-5", streaming=True
).bind_tools(tools)


def agent(state: State):
    return {"messages": [llm.invoke(state["messages"])]}


work_flow = StateGraph(State)
work_flow.add_node("agent", agent)
work_flow.add_node("tools", ToolNode(tools))
work_flow.add_edge(START, "agent")
work_flow.add_conditional_edges("agent", tools_condition)
work_flow.add_edge("tools", "agent")
graph = work_flow.compile()

QUESTION = "3 + 5를 add 툴로 계산하고, 결과를 한 문장으로 알려줘"


def text_of(content) -> str:
    """Anthropic 메시지의 content는 문자열이거나 블록 리스트다. 텍스트만 뽑는다."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def describe(msg) -> str:
    """메시지 한 개를 한 줄로 요약한다."""
    kind = type(msg).__name__
    parts = []
    if text := text_of(msg.content).strip():
        parts.append(repr(text[:60]))
    if calls := getattr(msg, "tool_calls", None):
        parts.append("tool_calls=" + ", ".join(f"{c['name']}({c['args']})" for c in calls))
    return f"{kind}: " + " ".join(parts)


def header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def run_updates() -> int:
    header("① stream_mode='updates'  → 노드별 변경분 {노드: 반환값}")
    n = 0
    for event in graph.stream({"messages": [("user", QUESTION)]}, stream_mode="updates"):
        n += 1
        for node, update in event.items():
            msgs = update["messages"]
            print(f"[{n}] 노드={node}  새 메시지 {len(msgs)}개")
            for m in msgs:
                print("      ", describe(m))
    return n


def run_values() -> int:
    header("② stream_mode='values'  → 매 단계 전체 상태")
    n = 0
    for state in graph.stream({"messages": [("user", QUESTION)]}, stream_mode="values"):
        n += 1
        msgs = state["messages"]
        print(f"[{n}] 전체 메시지 {len(msgs)}개 (마지막: {describe(msgs[-1])})")
    return n


def run_messages() -> int:
    header("③ stream_mode='messages'  → LLM 토큰 조각 (chunk, metadata)")
    n = 0
    current_node = None
    for chunk, metadata in graph.stream(
        {"messages": [("user", QUESTION)]}, stream_mode="messages"
    ):
        n += 1
        node = metadata["langgraph_node"]
        if node != current_node:  # 노드가 바뀔 때만 머리말 출력
            current_node = node
            print(f"\n  <{node}> ", end="")
        if type(chunk).__name__ == "ToolMessage":
            # 툴 결과는 토큰 조각이 아니라 완성된 메시지 한 개로 들어온다.
            print(f"[툴 결과] {chunk.content}", end="")
            continue
        if text := text_of(chunk.content):
            print(text, end="", flush=True)
        for tc in getattr(chunk, "tool_call_chunks", None) or []:
            # 툴 호출 인자도 JSON 조각으로 쪼개져 들어온다.
            if tc.get("name"):
                print(f"[tool_call {tc['name']}] ", end="")
            if tc.get("args"):
                print(tc["args"], end="", flush=True)
    print()
    return n


def run_combined() -> None:
    header("④ stream_mode=['updates', 'values', 'messages']  → (모드, 데이터) 튜플로 섞여서 나옴")
    counts = {"updates": 0, "values": 0, "messages": 0}
    for mode, data in graph.stream(
        {"messages": [("user", QUESTION)]},
        stream_mode=["updates", "values", "messages"],
    ):
        counts[mode] += 1
        if mode == "updates":
            print(f"  [updates]  {list(data.keys())[0]} 노드 완료")
        elif mode == "values":
            print(f"  [values]   메시지 {len(data['messages'])}개")
        # messages 모드는 조각이 많아 개수만 센다
    print("  모드별 이벤트 수:", counts)


if __name__ == "__main__":
    counts = {
        "updates": run_updates(),
        "values": run_values(),
        "messages": run_messages(),
    }
    run_combined()

    header("비교 요약 (같은 질문, 모드별 이벤트 수)")
    print(f"  updates : {counts['updates']:>4}개  ← 노드 실행 횟수만큼 (agent → tools → agent)")
    print(f"  values  : {counts['values']:>4}개  ← 입력 직후 1개 + 노드 실행 횟수")
    print(f"  messages: {counts['messages']:>4}개  ← LLM 토큰 조각 + 툴 결과 메시지 수")
