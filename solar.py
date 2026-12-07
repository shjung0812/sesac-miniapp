# Solar 를 호출하는 chat 함수입니다. 2일차 노트북의 chat 함수와 같습니다.
# 키는 호출할 때마다 환경 변수 UPSTAGE_API_KEY 에서 읽습니다.
# 내 컴퓨터에서는 app.py 가 .env 를 읽어 두고, 배포한 앱에서는 Streamlit Secrets 의 값이 들어옵니다.
import os

import requests

DEFAULT_URL = "https://api.upstage.ai/v1/chat/completions"


def chat(messages, model="solar-mini-4-5", **settings):
    # messages 를 보내고 응답 JSON 전체(result)를 돌려줍니다. settings 에는 temperature 같은 파라미터가 들어갑니다
    url = os.getenv("SOLAR_API_URL", DEFAULT_URL)
    headers = {"Authorization": "Bearer " + os.getenv("UPSTAGE_API_KEY", "")}
    body = {"model": model, "messages": messages, **settings}
    response = requests.post(url, headers=headers, json=body, timeout=(10, 120))
    response.raise_for_status()
    result = response.json()
    return result
