"""연습문제 2. 휴먼 인 더 루프 - 거부하면 다른 방법 시도

human_approval.py를 확장한다. 원래 예제는 사용자가 거부하면 그냥 끝났지만,
여기서는 거부 사실을 에이전트에게 알려 다른 수단(도구)을 시도하게 한다.

흐름
  1) agent가 툴 호출을 제안 → interrupt_before=["tools"]로 실행 직전에 멈춘다.
  2) 사용자 승인(y) → graph.invoke(None)으로 그대로 이어서 실행.
  3) 사용자 거부(n) → 대기 중인 tool_call에 대한 ToolMessage("사용자가 거부함: 사유")를
     update_state(..., as_node="tools")로 넣는다. tools 노드가 실행된 것처럼 기록되므로
     다음 단계는 agent가 되고, agent는 거부 결과를 보고 다른 도구를 고른다.
  4) 하네스 규칙: 이미 거부된 도구를 다시 제안하면 사용자에게 묻지 않고 코드에서 자동 거부한다.
     (프롬프트의 "같은 방법 반복 금지"만 믿지 않고 코드로 강제)
  5) 모든 수단이 거부되면 agent는 도구 없이 사용자에게 상황을 알리고 끝낸다.

실행
  python ex2_human_reject_retry.py           # 매번 y/n 입력
  python ex2_human_reject_retry.py n n y     # 응답을 미리 지정 (첫 번째 거부, 두 번째 거부, 세 번째 승인)
"""
import sys
from typing import Annotated

from typing_extensions import TypedDict
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv

load_dotenv()


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """이메일을 발송합니다."""
    return f"{to}에게 '{subject}' 이메일 발송 완료"


@tool
def send_slack_message(channel_or_user: str, text: str) -> str:
    """슬랙 채널 또는 사용자에게 메시지를 보냅니다."""
    return f"슬랙 {channel_or_user}에게 메시지 전송 완료"


@tool
def save_draft(title: str, body: str) -> str:
    """메시지를 보내지 않고 초안으로만 저장합니다. 사용자가 나중에 직접 검토 후 발송합니다."""
    return f"초안 '{title}' 저장 완료"


tools = [send_email, send_slack_message, save_draft]

SYSTEM_PROMPT = """너는 업무 연락을 대신 처리하는 비서다.
- 연락 수단: send_email, send_slack_message, save_draft(발송 없이 초안 저장).
- 모든 도구 실행 전에 사용자 승인을 받는다. 도구 결과가 "사용자가 거부함"이면 그 수단은 실패한 것이다.
- 거부된 도구는 다시 쓰지 말고, 거부 사유를 반영해 아직 시도하지 않은 다른 도구를 제안한다.
- 도구는 한 번에 하나만 호출한다.
- 시도할 수 있는 도구가 더 없으면 도구를 호출하지 말고, 무엇을 시도했고 왜 끝났는지 짧게 알린다.
- 도구가 성공하면 결과를 한두 문장으로 보고하고 끝낸다."""

llm = ChatAnthropic(model="claude-sonnet-5-5").bind_tools(tools, parallel_tool_calls=False)


def agent_node(state: State) -> dict:
    return {"messages": [llm.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])]}


work_flow = StateGraph(State)
work_flow.add_node("agent", agent_node)
work_flow.add_node("tools", ToolNode(tools))
work_flow.add_edge(START, "agent")
work_flow.add_conditional_edges("agent", tools_condition)
work_flow.add_edge("tools", "agent")

graph = work_flow.compile(checkpointer=MemorySaver(), interrupt_before=["tools"])


def reject(config: dict, tool_call: dict, reason: str) -> None:
    """대기 중인 tool_call을 '거부됨' 결과로 채워 넣는다. tools 노드를 건너뛴 효과."""
    graph.update_state(
        config,
        {"messages": [ToolMessage(
            content=f"사용자가 거부함: {reason}",
            tool_call_id=tool_call["id"],
            name=tool_call["name"],
        )]},
        as_node="tools",
    )


def main(scripted_answers: list[str]) -> None:
    config = {"configurable": {"thread_id": "reject_retry_demo"}}
    request = ("김 팀장(이메일 kim@example.com, 슬랙 @kim)에게 "
               "내일 회의 일정이 오후 3시로 바뀌었다고 알려줘")
    print("요청:", request)

    rejected_tools: set[str] = set()
    graph.invoke({"messages": [("user", request)]}, config=config)

    for attempt in range(1, 6):  # 무한 루프 방지
        snapshot = graph.get_state(config)
        if not snapshot.next:  # 그래프 종료 (agent가 도구 없이 답함)
            break

        call = snapshot.values["messages"][-1].tool_calls[0]
        print(f"\n[시도 {attempt}] 보류 중인 작업: {call['name']}")
        for k, v in call["args"].items():
            print(f"  {k}: {v}")

        # 하네스: 이미 거부된 도구면 묻지 않고 자동 거부
        if call["name"] in rejected_tools:
            print("  → 이미 거부한 수단이라 자동으로 거부합니다.")
            reject(config, call, f"{call['name']}은(는) 이미 거부됨. 다른 수단을 써야 함")
            graph.invoke(None, config=config)
            continue

        if scripted_answers:
            answer = scripted_answers.pop(0)
            print(f"승인할까요? (y/n): {answer}  (미리 지정한 응답)")
        else:
            answer = input("승인할까요? (y/n): ").strip()

        if answer.lower() == "y":
            graph.invoke(None, config=config)  # 멈춘 지점(tools)부터 계속 실행
        else:
            if scripted_answers or not sys.stdin.isatty():
                reason = "이 수단은 원하지 않음"
            else:
                reason = input("거부 사유 (엔터: 생략): ").strip() or "이 수단은 원하지 않음"
            rejected_tools.add(call["name"])
            reject(config, call, reason)
            graph.invoke(None, config=config)  # agent가 거부 결과를 보고 다른 방법을 제안

    final = graph.get_state(config)
    print("\n최종 응답:", final.values["messages"][-1].text)
    if final.next:
        print("(시도 횟수 한도에 도달해 중단했습니다.)")


if __name__ == "__main__":
    main(sys.argv[1:])
