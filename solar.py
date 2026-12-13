# LangChain의 Solar 채팅 모델을 설정합니다.
# 키는 환경 변수 UPSTAGE_API_KEY 에서 읽습니다.
import os

from langchain_upstage import ChatUpstage

DEFAULT_URL = "https://api.upstage.ai/v1/chat/completions"
CHAT_COMPLETIONS_SUFFIX = "/chat/completions"


def _api_base_url():
    """기존 전체 엔드포인트 설정과 LangChain의 base URL 설정을 연결한다."""
    url = os.getenv("SOLAR_API_URL", DEFAULT_URL).rstrip("/")
    if url.endswith(CHAT_COMPLETIONS_SUFFIX):
        return url[: -len(CHAT_COMPLETIONS_SUFFIX)]
    return url


def create_chat_model(model="solar-mini-4-5", **settings):
    """Solar 설정으로 LangChain ChatUpstage 인스턴스를 만든다."""
    return ChatUpstage(
        model=model,
        api_key=os.getenv("UPSTAGE_API_KEY") or None,
        base_url=_api_base_url(),
        timeout=(10, 120),
        max_retries=0,
        **settings,
    )
