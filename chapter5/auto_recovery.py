from anthropic import Anthropic
from pydantic import BaseModel
import json
 
client = Anthropic()
 
def call_with_recovery(
    messages: list[dict],
    response_model: type[BaseModel],
    max_retries: int = 3
) -> BaseModel | None:
    """LLM 호출 + Pydantic 검증, 실패 시 자동 재시도"""
 
    for attempt in range(max_retries):
        system_text = next((m["content"] for m in messages
                             if m["role"] == "system"), "")
        chat_msgs = [m for m in messages if m["role"] != "system"]
        response = client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=1024,
            system=system_text,
            messages=chat_msgs
        )

        raw = "".join(b.text for b in response.content if b.type == "text")
 
        try:
            data = json.loads(raw)
            return response_model.model_validate(data)
        except Exception as e:
            print(f"[시도 {attempt + 1}] 검증 실패: {e}")

            # 에러 정보를 대화에 추가해서 LLM이 수정하도록 유도
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"출력이 올바르지 않습니다. 오류: {e}. 올바른 형식으로 다시 시도하세요."
            })
 
    print("최대 재시도 횟수 초과")
    return None

