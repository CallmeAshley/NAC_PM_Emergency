import os
import json
import time
from typing import List, Tuple, Optional, Any
import openai

openai.api_key = os.getenv("OPENAI_API_KEY")

def ask_gpt5(
    messages: List[dict],
    model: str = "gpt-5",
    expect_json: bool = False,
    timeout: float = 60.0,
    max_retries: int = 2,
    backoff_init: float = 1.0,
) -> Tuple[Any, dict]:
    """
    - expect_json=True: 서버에 JSON 전용 응답을 요청(response_format=json_object).
    - timeout: 요청 타임아웃(초).
    - max_retries: 429/5xx 등의 일시 오류에 대해 가벼운 재시도.
    """
    kwargs = {
        "model": model,
        "messages": messages,
        "request_timeout": timeout,  # openai==0.28.x 계열에서 사용
    }
    if expect_json:
        # JSON 강제: 비정형 응답 확률을 크게 낮춰 꼬리시간 감소
        kwargs["response_format"] = {"type": "json_object"}

    backoff = backoff_init
    last_err: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            resp = openai.ChatCompletion.create(**kwargs)
            usage = resp.get("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            reply = resp["choices"][0]["message"]["content"].strip()

            # JSON 강제 시: reply는 JSON 문자열이어야 함
            try:
                parsed = json.loads(reply)
                return parsed, usage  # dict 혹은 list 반환 가능 (보통 dict)
            except json.JSONDecodeError:
                # 혹시를 대비한 폴백: 중괄호 감지 시 재파싱 시도
                if reply.startswith("{") and reply.endswith("}"):
                    try:
                        return json.loads(reply), usage
                    except Exception:
                        pass
                if reply.startswith("[") and reply.endswith("]"):
                    try:
                        return json.loads(reply), usage
                    except Exception:
                        pass
                return reply, usage  # 최후 폴백(문자열)

        except Exception as e:
            last_err = e
            if attempt >= max_retries:
                print(f"ChatGPT API 오류 발생(최종): {e}")
                return "error", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            time.sleep(backoff)
            backoff = min(backoff * 2, 8.0)
