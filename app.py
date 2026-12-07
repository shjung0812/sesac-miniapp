# 미니 앱: Streamlit 화면 하나에 Solar 호출을 이은 앱입니다.
# 실행: uv run streamlit run app.py
# "바꿀 자리" 주석 세 곳을 내 주제에 맞게 바꿉니다.
import os

import requests
import streamlit as st
from dotenv import load_dotenv

from solar import chat

# 바꿀 자리: SYSTEM_PROMPT 와 생성 파라미터
SYSTEM_PROMPT = "너는 글을 요약하는 도우미다. 받은 글을 한국어 다섯 줄로 요약한다. 글에 없는 내용은 쓰지 않는다."
MODEL = "solar-mini-4-5"
TEMPERATURE = 0.3  # 낮을수록 같은 입력에 비슷한 답이 나옵니다
MAX_TOKENS = 2000  # 답 길이의 상한(토큰 수). 작으면 답이 중간에 잘립니다

KEY_HELP = ".env 파일에 UPSTAGE_API_KEY=키 한 줄을 적고 저장합니다. 배포한 앱은 Streamlit Secrets 에 같은 이름으로 넣습니다."


# 바꿀 자리: 기능 함수 두 자리. 기능 1 은 예시입니다. 기능 2 는 같은 모양으로 이 아래에 만듭니다
def feature_1(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    result = chat(messages, model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    return result["choices"][0]["message"]["content"]


def error_text(error):
    # 호출 실패를 상태 코드별 한글 안내로 바꿉니다
    if isinstance(error, requests.HTTPError):
        code = error.response.status_code
        if code == 401:
            return "키가 맞지 않습니다(401). .env 의 UPSTAGE_API_KEY 를 확인합니다. 배포한 앱은 Streamlit Secrets 를 확인합니다."
        if code == 403:
            return "이 키로는 호출할 수 없습니다(403). Upstage Console 에서 크레딧을 확인합니다."
        if code == 429:
            return "요청이 많아 잠시 막혔습니다(429). 잠시 뒤 다시 누릅니다."
        return f"Solar 가 답하지 못했습니다(상태 코드 {code}). 잠시 뒤 다시 누릅니다."
    return "Solar 에 연결하지 못했습니다. 인터넷 연결을 확인하고 다시 누릅니다."


def run_feature(feature, *inputs):
    # 키를 확인하고 기능 함수를 호출합니다. 실패하면 한글 안내를 보이고 None 을 돌려줍니다
    # inputs 에는 기능 함수에 넘길 입력이 차례로 들어갑니다(예: run_feature(feature_1, text))
    if not os.getenv("UPSTAGE_API_KEY"):
        st.warning("API 키가 없어 호출하지 않았습니다. " + KEY_HELP)
        return None
    try:
        with st.spinner("Solar 가 답을 쓰고 있습니다"):
            return feature(*inputs)
    except (KeyError, IndexError, ValueError):  # 답이 예상과 다른 모양일 때
        st.error("Solar 가 예상과 다른 응답을 돌려줬습니다. 잠시 뒤 다시 누릅니다.")
    except requests.RequestException as error:
        st.error(error_text(error))
    return None


load_dotenv(".env", override=True)  # 화면을 다시 그릴 때마다 .env 를 다시 읽습니다

# 바꿀 자리: 화면 글(탭 제목, 제목, 설명, 입력 칸 이름, 버튼 글자, 안내 문장)
st.set_page_config(page_title="글 다섯 줄 요약")
st.title("글 다섯 줄 요약")
st.write("글을 붙여 넣고 버튼을 누르면 Solar 가 다섯 줄로 요약합니다.")
if not os.getenv("UPSTAGE_API_KEY"):
    st.warning("API 키가 없습니다. " + KEY_HELP)

text = st.text_area("요약할 글")
if st.button("요약하기", type="primary"):
    if not text.strip():
        st.info("입력 칸이 비어 있습니다. 내용을 적은 뒤 다시 누릅니다.")  # 빈 입력은 호출하지 않습니다
    else:
        answer = run_feature(feature_1, text)
        if answer:
            st.write(answer)
