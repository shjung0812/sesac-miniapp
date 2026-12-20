"""문서에서 업무 모델을 제안하고 근거를 검토하는 Streamlit 앱."""
import html
import json
import os
import re
import uuid
from difflib import SequenceMatcher
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

import openai
import streamlit as st
from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import UpstageEmbeddings
from pydantic import BaseModel, ConfigDict

from rag import search_similar_chunks, split_document_into_chunks
from solar import create_chat_model

load_dotenv(".env", override=False)

# 바꿀 자리: SYSTEM_PROMPT 와 생성 파라미터
SYSTEM_PROMPT = """당신은 업무 문서에서 업무 모델을 추출하는 분석기다. 입력 문서에 없는 이름, 수치, 단계, 관계를 만들지 않는다.
개인의 실명이나 연락처를 항목 이름, 설명, 근거 인용에 포함하지 않는다. 업무 역할 이름을 사용한다.
업무와 무관한 내용이면 is_relevant=false, items=[]로 반환하고 업무 문서를 요청한다.
모든 항목의 evidence_ids는 evidence 배열의 ID를 가리켜야 하며, quote는 입력에서 그대로 복사한 연속 문자열이어야 한다. 띄어쓰기, 기호, 문장부호를 고치거나 말줄임표를 덧붙이지 않는다.
각 evidence_ids에는 그 항목의 이름, 행동, 조건을 실제로 뒷받침하는 인용만 연결한다. 관계 항목은 관계 표현과 출발점·도착점이 함께 뒷받침되는 인용을 연결한다.
개인정보가 문장에 나오면 개인정보를 포함하지 않는 인접한 원문 구간을 그대로 인용한다.
명시된 내용은 직접 기재, 문맥으로 연결한 내용은 문맥상 추론, 판단하기 어려운 내용은 확인 필요로 구분한다.
응답은 아래 JSON 스키마에 맞춰 반환한다. 모든 필드를 포함한다. 해당하지 않는 predicate, condition, order는 null, option_labels는 빈 배열로 적는다. irrelevant_reason은 업무 관련 문서면 빈 문자열로 적는다.
{
  "title": "모델 이름", "summary": "업무 요약", "is_relevant": true,
  "irrelevant_reason": "",
  "evidence": [{"id": "ev1", "quote": "입력에서 그대로 복사한 문장"}],
  "items": [
    {"id": "item1", "type": "대상", "name": "대상 이름", "description": "설명", "links": [], "evidence_ids": ["ev1"], "interpretation": "직접 기재", "details": {"predicate": null, "condition": null, "option_labels": [], "order": null}},
    {"id": "item2", "type": "대상", "name": "다른 대상", "description": "설명", "links": [], "evidence_ids": ["ev1"], "interpretation": "직접 기재", "details": {"predicate": null, "condition": null, "option_labels": [], "order": null}},
    {"id": "rel1", "type": "관계", "name": "관계 이름", "description": "설명", "links": ["item1", "item2"], "evidence_ids": ["ev1"], "interpretation": "직접 기재", "details": {"predicate": "관계 종류", "condition": null, "option_labels": [], "order": null}}
  ]
}
links에는 입력 문서에서 식별한 다른 항목의 실제 ID를 넣는다. 위 예시의 item1, item2는 형식 예시이므로 실제 응답에서는 실제 항목 ID로 바꾼다. 관계 항목 links에는 반드시 서로 다른 기존 항목 ID 두 개만 넣는다. 첫 ID는 출발점, 둘째 ID는 도착점이다. 관계 항목의 출발점이나 도착점을 찾지 못하면 그 관계를 만들지 않는다.
분기 항목 links의 순서와 details.option_labels의 순서를 맞추고, 각 분기의 조건을 설명한다.
업무 및 흐름 항목은 가능한 경우 담당 역할, 대상, 선행 조건, 결과를 설명에 담는다. details.order는 문서에서 순서를 확인할 수 있을 때만 정수로 적고, 불확실하거나 없으면 생략한다. 항목 배열 순서는 문서에 나온 순서를 따른다.
"""
MODEL = os.getenv("SOLAR_MODEL", "solar-mini-4-5")
TEMPERATURE = 0.1
MAX_TOKENS = 6000
MAX_DOCUMENT_CHARS = 25_000
ITEM_TYPES = ("대상", "역할", "업무", "관계", "흐름", "분기")
INTERPRETATIONS = ("직접 기재", "문맥상 추론", "확인 필요")


class EvidenceOutput(BaseModel):
    """구조화된 출력의 원문 근거."""

    model_config = ConfigDict(extra="forbid")

    id: str
    quote: str


class ItemDetailsOutput(BaseModel):
    """항목별 추가 정보. 모든 키를 고정해 strict JSON Schema를 만든다."""

    model_config = ConfigDict(extra="forbid")

    predicate: str | None
    condition: str | None
    option_labels: list[str]
    order: int | None


class ModelItemOutput(BaseModel):
    """대상, 역할, 업무, 관계, 흐름 또는 분기 항목."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: Literal["대상", "역할", "업무", "관계", "흐름", "분기"]
    name: str
    description: str
    links: list[str]
    evidence_ids: list[str]
    interpretation: Literal["직접 기재", "문맥상 추론", "확인 필요"]
    details: ItemDetailsOutput


class AnalysisOutput(BaseModel):
    """Solar가 반환할 전체 업무 모델 분석 결과."""

    model_config = ConfigDict(extra="forbid")

    title: str
    summary: str
    is_relevant: bool
    irrelevant_reason: str
    evidence: list[EvidenceOutput]
    items: list[ModelItemOutput]


def feature_1(text, retry_feedback=None):
    """LangChain 스키마 기반 구조화 출력으로 Solar 분석을 요청한다."""
    request_text = "다음 문서를 분석해 업무 모델 JSON을 작성하세요.\n\n" + text
    if retry_feedback:
        request_text += (
            "\n\n앞선 응답을 검증하지 못했습니다. 검증 오류: " + retry_feedback
            + "\n입력 원문과 아래 JSON 규칙을 다시 확인해 오류를 바로잡은 전체 JSON을 작성하세요. "
            + "관계 항목 links에는 실제로 존재하는 서로 다른 항목 ID 두 개를 출발점, 도착점 순서로 넣으세요. "
            + "근거 인용은 원문에서 연속된 문자열 그대로 복사하고 개인정보는 인용하지 마세요. "
            + "각 항목에는 그 항목의 이름, 행동, 조건 또는 관계를 실제로 뒷받침하는 인용만 연결하세요."
        )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{request_text}"),
    ])
    structured_model = create_chat_model(
        model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS
    ).with_structured_output(AnalysisOutput, method="json_schema", strict=True)
    chain = prompt | structured_model
    try:
        result = chain.invoke({"system_prompt": SYSTEM_PROMPT, "request_text": request_text})
        return result.model_dump()
    except OutputParserException as exc:
        raise ValueError("응답을 정의된 JSON 스키마로 검증하지 못했습니다. 다시 분석하거나 입력을 줄여 주세요.") from exc


class CitationValidationError(ValueError):
    """응답의 인용문이 입력 원문에서 확인되지 않을 때 발생한다."""


class UnsupportedEvidenceError(ValueError):
    """인용문에 항목 내용을 뒷받침하는 표현이 없을 때 발생한다."""


_EVIDENCE_STOPWORDS = {
    "업무", "항목", "정보", "내용", "관련", "업무흐름", "절차", "단계", "관계",
    "모델", "처리", "진행", "상태", "경우", "결과", "사항", "확인필요",
}
_KOREAN_SUFFIXES = (
    "으로부터", "에게서", "에서는", "으로는", "에게는", "까지는", "부터는",
    "에게", "에서", "으로", "와는", "과는", "까지", "부터", "보다", "처럼",
    "은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "도", "로", "만",
)


def _content_terms(value):
    """조사 차이를 줄인 한글·영문·숫자 핵심어를 추출한다."""
    terms = set()
    for token in re.findall(r"[가-힣A-Za-z0-9]+", str(value).casefold()):
        candidates = {token}
        for suffix in _KOREAN_SUFFIXES:
            if token.endswith(suffix) and len(token) - len(suffix) >= 2:
                candidates.add(token[: -len(suffix)])
        terms.update(term for term in candidates if len(term) >= 2 and term not in _EVIDENCE_STOPWORDS)
    return terms


def _evidence_supports_item(item, evidence, items_by_id):
    """인용문에 항목의 핵심 표현이 있는지 보수적으로 확인한다."""
    quote = re.sub(r"\s+", "", evidence["quote"]).casefold()
    details = item.get("details", {})
    identity_text = [item.get("name", "")]
    for key in ("predicate", "condition", "option_labels"):
        value = details.get(key, "")
        identity_text.extend(value if isinstance(value, list) else [value])

    anchors = set().union(*(_content_terms(value) for value in identity_text))
    matched = any(term in quote for term in anchors)
    if item.get("type") == "관계":
        endpoint_terms = set().union(*(
            _content_terms(items_by_id[link].get("name", ""))
            for link in item.get("links", []) if link in items_by_id
        ))
        # 관계는 관계 표현과 연결 대상 표현이 모두 인용문에서 확인되어야 한다.
        endpoint_matched = any(term in quote for term in endpoint_terms)
        return matched and endpoint_matched
    if not matched:
        # 이름만으로 표현하기 어려운 업무는 설명의 핵심어를 보조 근거로 확인한다.
        description_terms = _content_terms(item.get("description", ""))
        matched = any(term in quote for term in description_terms)
    return matched


# 바꿀 자리: 기능 함수 두 자리. 기능 1 은 업무 모델 분석이며, 비교와 승인은 아래 로컬 함수에서 처리합니다.
def parse_and_validate_response(data, source_text):
    """LangChain 파서 결과의 구조, ID 연결, 인용문을 검증한다."""
    if not isinstance(data, dict) or not isinstance(data.get("evidence"), list) or not isinstance(data.get("items"), list):
        raise ValueError("응답에 evidence 또는 items 목록이 없습니다. 다시 분석해 주세요.")
    if not isinstance(data.get("is_relevant"), bool):
        raise ValueError("응답의 업무 관련 여부가 올바르지 않습니다. 다시 분석해 주세요.")
    if not isinstance(data.get("title", ""), str) or not isinstance(data.get("summary", ""), str):
        raise ValueError("모델 이름 또는 요약 형식이 올바르지 않습니다. 다시 분석해 주세요.")

    evidence_by_id = {}
    for evidence in data["evidence"]:
        if not isinstance(evidence, dict) or not isinstance(evidence.get("id"), str) or not isinstance(evidence.get("quote"), str):
            raise ValueError("근거 형식이 올바르지 않습니다. 다시 분석해 주세요.")
        if evidence["id"] in evidence_by_id:
            raise ValueError("근거 ID가 중복되었습니다. 다시 분석해 주세요.")
        if not evidence["quote"].strip() or evidence["quote"] not in source_text:
            raise CitationValidationError("원문에서 찾을 수 없는 인용이 있습니다.")
        evidence_by_id[evidence["id"]] = evidence

    item_ids = set()
    for item in data["items"]:
        if not isinstance(item, dict):
            raise ValueError("항목 형식이 올바르지 않습니다. 다시 분석해 주세요.")
        required = ("id", "type", "name", "description", "links", "evidence_ids", "interpretation")
        if any(key not in item for key in required):
            raise ValueError("필수 항목이 빠졌습니다. 다시 분석해 주세요.")
        if not all(isinstance(item[key], str) for key in ("id", "type", "name", "description", "interpretation")):
            raise ValueError("항목의 이름 또는 설명 형식이 올바르지 않습니다.")
        if item["type"] not in ITEM_TYPES or item["interpretation"] not in INTERPRETATIONS:
            raise ValueError("항목 종류 또는 해석 구분이 올바르지 않습니다.")
        if not item["id"].strip() or item["id"] in item_ids or not item["name"].strip():
            raise ValueError("항목 ID가 중복되었거나 이름이 비어 있습니다.")
        if not isinstance(item["links"], list) or not all(isinstance(link, str) for link in item["links"]):
            raise ValueError("항목 연결 형식이 올바르지 않습니다.")
        if not isinstance(item["evidence_ids"], list) or not item["evidence_ids"]:
            raise ValueError("근거가 없는 항목이 있습니다. 다시 분석해 주세요.")
        if any(evidence_id not in evidence_by_id for evidence_id in item["evidence_ids"]):
            raise ValueError("항목이 존재하지 않는 근거 ID를 가리킵니다.")
        if not isinstance(item.get("details", {}), dict):
            raise ValueError("항목 세부 정보 형식이 올바르지 않습니다.")
        details = item.get("details", {})
        if any(
            key in details and details[key] is not None and not isinstance(details[key], str)
            for key in ("predicate", "condition")
        ):
            raise ValueError("관계 또는 분기 세부 정보 형식이 올바르지 않습니다.")
        if "option_labels" in details and (not isinstance(details["option_labels"], list) or not all(isinstance(label, str) for label in details["option_labels"])):
            raise ValueError("분기 선택지 형식이 올바르지 않습니다.")
        if "order" in details:
            order = details["order"]
            if isinstance(order, bool):
                details.pop("order")
            elif isinstance(order, (int, float)):
                pass
            elif isinstance(order, str):
                match = re.fullmatch(r"\s*(?:제\s*)?(\d+)\s*(?:단계|단|번)?\s*", order)
                if match:
                    details["order"] = int(match.group(1))
                else:
                    details.pop("order")
            else:
                details.pop("order")
        item_ids.add(item["id"])
    for item in data["items"]:
        if any(link not in item_ids for link in item["links"]):
            raise ValueError("항목 연결이 존재하지 않는 ID를 가리킵니다.")
        if item["type"] == "관계" and (len(item["links"]) != 2 or item["links"][0] == item["links"][1]):
            raise ValueError("관계 항목에는 출발점과 도착점이 필요합니다.")
        if item["type"] == "분기":
            labels = item.get("details", {}).get("option_labels", [])
            if len(item["links"]) < 2 or not isinstance(labels, list) or len(labels) != len(item["links"]):
                raise ValueError("분기 항목에는 조건별 연결과 선택지가 필요합니다.")
    items_by_id = {item["id"]: item for item in data["items"]}
    for item in data["items"]:
        for evidence_id in item["evidence_ids"]:
            if not _evidence_supports_item(item, evidence_by_id[evidence_id], items_by_id):
                raise UnsupportedEvidenceError(
                    "항목을 뒷받침하는 표현이 연결된 인용에서 확인되지 않습니다."
                )
    if not data["is_relevant"] and data["items"]:
        raise ValueError("업무와 무관한 입력에 업무 항목이 포함되어 있습니다.")
    return data


def _now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def _new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _normalize(value):
    return re.sub(r"\s+", "", value).casefold()


def _model_version(model):
    return model["versions"][-1]


def _new_model(analysis):
    return {
        "schema_version": 1,
        "model_id": _new_id("model"),
        "name": analysis.get("title") or "새 업무 모델",
        "versions": [{
            "version_id": _new_id("version"), "created_at": _now(),
            "summary": analysis.get("summary", ""),
            "items": analysis["items"], "evidence": analysis["evidence"],
        }],
    }


def _compare_items(old_items, new_items):
    """이름과 종류를 기준으로 보수적으로 대응시킨다."""
    old_by_key = {(item["type"], _normalize(item["name"])): item for item in old_items}
    old_names = {item["id"]: (item["type"], _normalize(item["name"])) for item in old_items}
    new_names = {item["id"]: (item["type"], _normalize(item["name"])) for item in new_items}
    new_to_old = {}
    rows = []
    matched_old = set()
    for new in new_items:
        old = old_by_key.get((new["type"], _normalize(new["name"])))
        ambiguous_match = False
        if old is None:
            similar = [
                (SequenceMatcher(None, _normalize(candidate["name"]), _normalize(new["name"])).ratio(), candidate)
                for candidate in old_items if candidate["type"] == new["type"]
            ]
            if similar:
                similarity, candidate = max(similar, key=lambda pair: pair[0])
                if similarity >= 0.72:
                    old = candidate
                    ambiguous_match = True
        if old is None:
            status = "추가" if new["interpretation"] == "직접 기재" else "확인 필요"
        else:
            matched_old.add(old["id"])
            new_to_old[new["id"]] = old["id"]
            if ambiguous_match:
                status = "확인 필요"
            else:
                old_links = [old_names.get(link, ("", _normalize(link))) for link in old.get("links", [])]
                new_links = [new_names.get(link, ("", _normalize(link))) for link in new.get("links", [])]
                unchanged = (
                    old.get("description", "") == new.get("description", "")
                    and old_links == new_links
                    and old.get("details", {}) == new.get("details", {})
                )
                if unchanged:
                    status = "유지"
                elif new["interpretation"] == "직접 기재":
                    status = "수정 후보"
                else:
                    status = "확인 필요"
        rows.append({"status": status, "new": new, "old": old})
    # 새 자료만으로 기존 모델의 삭제를 제안하지 않으며, 대응하지 않은 기존 항목은 유지한다.
    for old in old_items:
        if old["id"] not in matched_old:
            rows.append({"status": "유지", "new": None, "old": old})
    return rows, new_to_old


def _apply_approved(model, base_version, analysis, rows, approved_ids):
    old_version = base_version
    items = [dict(item) for item in old_version["items"]]
    by_id = {item["id"]: item for item in items}
    approved = [row for row in rows if row["new"] and row["new"]["id"] in approved_ids]
    remap = {}
    for row in rows:
        if row["new"] and row["old"]:
            remap[row["new"]["id"]] = row["old"]["id"]
    for row in approved:
        new = row["new"]
        old = row["old"]
        if old is None:
            remap[new["id"]] = _new_id("item")
    evidence = [dict(item) for item in old_version["evidence"]]
    evidence_remap = {}
    for entry in analysis["evidence"]:
        evidence_remap[entry["id"]] = _new_id("evidence")
        evidence.append({**entry, "id": evidence_remap[entry["id"]]})
    for row in approved:
        new = dict(row["new"])
        new_id = remap[new["id"]]
        new["id"] = new_id
        new["links"] = [remap.get(link, link) for link in new["links"] if link in remap or link in by_id]
        new["evidence_ids"] = [evidence_remap[evidence_id] for evidence_id in new["evidence_ids"]]
        # 관계가 가리키는 기존 ID와 승인한 신규 ID만 남긴다.
        by_id[new_id] = new
    items = list(by_id.values())
    version = {
        "version_id": _new_id("version"), "created_at": _now(),
        "based_on_version_id": old_version["version_id"],
        "summary": analysis.get("summary", ""), "items": items,
        "evidence": evidence,
    }
    updated = {**model, "versions": [*model["versions"], version]}
    if analysis.get("title"):
        updated["name"] = analysis["title"]
    return updated


def _escape_dot(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _graph_edge_label(value):
    escaped = html.escape(str(value), quote=False).replace("\n", "<BR/>")
    return (
        '<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4">'
        f'<TR><TD BGCOLOR="#fff4cc"><FONT COLOR="#243b53">{escaped}</FONT></TD></TR>'
        "</TABLE>>"
    )


def _graph_dot(items):
    node_items = [item for item in items if item["type"] != "관계"]
    by_id = {item["id"]: item for item in items}
    shape = {"대상": "ellipse", "역할": "box", "업무": "box", "흐름": "box", "분기": "diamond"}
    lines = ["digraph 업무모델 {", "  rankdir=LR;", '  graph [bgcolor="transparent", nodesep="0.45", ranksep="0.65"];', '  node [fontname="sans-serif", style="filled", fillcolor="#eef4ff", color="#6684b8"];', '  edge [fontname="sans-serif", color="#61718d", fontcolor="#243b53"];']
    for item in node_items:
        label = item["name"]
        if item["type"] == "분기" and item.get("details", {}).get("condition"):
            label += "\n" + item["details"]["condition"]
        lines.append(f'  "{_escape_dot(item["id"])}" [label="{_escape_dot(label)}", shape={shape.get(item["type"], "box")}];')
    for item in items:
        if item["type"] == "관계" and len(item["links"]) == 2:
            source, target = item["links"]
            if source in by_id and target in by_id:
                label = item.get("details", {}).get("predicate") or item["name"]
                lines.append(f'  "{_escape_dot(source)}" -> "{_escape_dot(target)}" [label={_graph_edge_label(label)}];')
        elif item["type"] != "관계":
            labels = item.get("details", {}).get("option_labels", []) if item["type"] == "분기" else []
            for index, target in enumerate(item.get("links", [])):
                if target in by_id and target != item["id"]:
                    label = labels[index] if index < len(labels) else ""
                    lines.append(f'  "{_escape_dot(item["id"])}" -> "{_escape_dot(target)}" [label={_graph_edge_label(label)}];')
    lines.append("}")
    return "\n".join(lines)


def _render_evidence(item, evidence_by_id):
    for evidence_id in item.get("evidence_ids", []):
        evidence = evidence_by_id.get(evidence_id)
        if evidence:
            st.caption(f"근거 · {evidence.get('quote', '')}")
    if item.get("interpretation"):
        st.caption("해석 구분 · " + item["interpretation"])
    if item.get("uncertainty_reason"):
        st.caption("확인할 점 · " + item["uncertainty_reason"])


def _render_analysis(analysis, model_key="current_analysis"):
    st.subheader(analysis.get("title") or "분석 결과")
    if analysis.get("summary"):
        st.write(analysis["summary"])
    if not analysis.get("is_relevant"):
        st.info(analysis.get("irrelevant_reason") or "업무 흐름 자료로 보기 어렵습니다. 관련 업무 문서를 입력해 주세요.")
        return
    items = analysis["items"]
    if not items:
        st.info("업무 구조를 찾지 못했습니다. 업무 단계와 담당 역할이 드러나는 자료를 입력해 주세요.")
        return
    st.markdown("#### 업무 관계도")
    st.graphviz_chart(_graph_dot(items), use_container_width=True)
    st.markdown("#### 업무 흐름 순서")
    ordered = [item for item in items if item["type"] in ("업무", "흐름", "분기")]
    ordered.sort(key=lambda item: item.get("details", {}).get("order") if isinstance(item.get("details", {}).get("order"), (int, float)) else 10**9)
    if ordered:
        st.write(" → ".join(item["name"] for item in ordered))
    else:
        st.caption("순서가 있는 업무 단계가 없습니다.")
    st.markdown("#### 연결되지 않은 항목")
    linked = {target for item in items for target in item.get("links", [])}
    unlinked = [item["name"] for item in items if item["type"] != "관계" and item["id"] not in linked and not item.get("links")]
    st.write(", ".join(unlinked) if unlinked else "없음")
    evidence_by_id = {evidence["id"]: evidence for evidence in analysis["evidence"]}
    st.markdown("#### 항목과 원문 근거")
    for item in items:
        label = f"{item['type']} · {item['name']} · {item['interpretation']}"
        with st.expander(label):
            if item.get("description"):
                st.write(item["description"])
            if item.get("links"):
                names = {other["id"]: other["name"] for other in items}
                st.caption("연결 · " + " → ".join(names.get(link, link) for link in item["links"]))
            if item.get("details"):
                details = {key: value for key, value in item["details"].items() if value not in (None, "", [], {})}
                if details:
                    st.json(details)
            _render_evidence(item, evidence_by_id)
    names = {f"{item['type']} · {item['name']}": item for item in items}
    selection = st.selectbox("항목을 선택해 근거 보기", list(names), key=f"{model_key}_selection")
    selected = names[selection]
    st.info(selected.get("description") or selected["name"])
    _render_evidence(selected, evidence_by_id)


def _valid_imported_model(upload):
    try:
        model = json.loads(upload.getvalue().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("UTF-8 JSON 파일을 읽을 수 없습니다.")
    if not isinstance(model, dict) or model.get("schema_version") != 1:
        raise ValueError("지원하는 업무 모델 JSON 형식이 아닙니다.")
    if not isinstance(model.get("model_id"), str) or not isinstance(model.get("versions"), list) or not model["versions"]:
        raise ValueError("모델 ID 또는 버전 정보가 없습니다.")
    for version in model["versions"]:
        if not isinstance(version, dict) or not isinstance(version.get("items"), list) or not isinstance(version.get("evidence"), list):
            raise ValueError("모델 버전의 항목 또는 근거 형식이 올바르지 않습니다.")
        ids = {item.get("id") for item in version["items"] if isinstance(item, dict)}
        if len(ids) != len(version["items"]):
            raise ValueError("모델 항목 ID가 중복되었거나 형식이 올바르지 않습니다.")
        evidence_ids = {evidence.get("id") for evidence in version["evidence"] if isinstance(evidence, dict)}
        for item in version["items"]:
            if not isinstance(item, dict) or not all(link in ids for link in item.get("links", [])):
                raise ValueError("모델의 연결이 존재하지 않는 항목을 가리킵니다.")
            if not all(evidence_id in evidence_ids for evidence_id in item.get("evidence_ids", [])):
                raise ValueError("모델 항목의 근거 연결이 올바르지 않습니다.")
    return model


# 바꿀 자리: 화면 글(탭 제목, 제목, 설명, 입력 칸 이름, 버튼 글자, 안내 문장)
st.set_page_config(page_title="세계모델 작업대", layout="wide")
st.title("세계모델 작업대")
st.write("업무 문서에서 대상, 담당 역할, 관계와 흐름을 찾아 근거와 함께 검토합니다.")

if "models" not in st.session_state:
    st.session_state.models = {}
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "source_text" not in st.session_state:
    st.session_state.source_text = ""
if "rag_answer" not in st.session_state:
    st.session_state.rag_answer = None

with st.sidebar:
    st.subheader("저장된 업무 모델")
    upload = st.file_uploader("JSON 모델 불러오기", type=["json"])
    if upload is not None and st.button("모델 가져오기"):
        try:
            imported = _valid_imported_model(upload)
            st.session_state.models[imported["model_id"]] = imported
            st.success("모델을 불러왔습니다.")
        except ValueError as exc:
            st.error(str(exc))
    if st.session_state.models:
        model_ids = list(st.session_state.models)
        selected_model_id = st.selectbox(
            "기준 모델", model_ids,
            format_func=lambda model_id: st.session_state.models[model_id].get("name", model_id),
            key="selected_model_id",
        )
        selected_model = st.session_state.models[selected_model_id]
        versions = selected_model["versions"]
        version_ids = [version["version_id"] for version in versions]
        selected_version_id = st.selectbox(
            "비교할 버전", version_ids,
            format_func=lambda version_id: f"버전 {version_ids.index(version_id) + 1} · {versions[version_ids.index(version_id)]['created_at']}",
            key="selected_version_id",
        )
        selected_version = next(version for version in versions if version["version_id"] == selected_version_id)
        download_model = {**selected_model, "versions": versions[: versions.index(selected_version) + 1]}
        st.download_button(
            "선택한 버전까지 JSON 저장", json.dumps(download_model, ensure_ascii=False, indent=2),
            file_name=f"업무모델_{selected_model_id}.json", mime="application/json",
        )
    else:
        selected_model_id = None
        selected_version = None
        st.caption("분석 결과를 새 모델로 저장하거나 JSON 파일을 불러오면 여기에 표시됩니다.")

mode = st.radio("작업", ["새 업무 모델 만들기", "기존 모델과 비교하기"], horizontal=True)
if mode == "기존 모델과 비교하기" and not selected_model_id:
    st.info("먼저 모델을 분석해 저장하거나 JSON 모델을 불러와 주세요.")

document = st.text_area("업무 문서", height=240, key="document_input")
st.caption(f"문서당 {MAX_DOCUMENT_CHARS:,}자까지 입력할 수 있습니다.")
if len(document) > MAX_DOCUMENT_CHARS:
    st.error(f"입력이 {len(document) - MAX_DOCUMENT_CHARS:,}자 초과했습니다. 핵심 업무 구간만 남겨 {MAX_DOCUMENT_CHARS:,}자 이하로 줄여 주세요.")

if st.button("분석", type="primary", disabled=(mode == "기존 모델과 비교하기" and not selected_model_id)):
    st.session_state.analysis = None
    st.session_state.rag_answer = None
    if not document.strip():
        st.info("입력 칸이 비어 있습니다. 업무 문서를 입력해 주세요.")
    elif len(document) > MAX_DOCUMENT_CHARS:
        st.error(f"입력이 {len(document) - MAX_DOCUMENT_CHARS:,}자 초과했습니다. {MAX_DOCUMENT_CHARS:,}자 이하로 줄여 주세요.")
    elif not os.getenv("UPSTAGE_API_KEY"):
        st.error("Solar 설정이 없습니다. 실행 환경의 API 키 설정을 확인해 주세요.")
    else:
        try:
            with st.spinner("업무 구조와 원문 근거를 분석하고 있습니다..."):
                raw = feature_1(document)
            try:
                analysis = parse_and_validate_response(raw, document)
            except ValueError as validation_error:
                with st.spinner("분석 결과의 구조와 근거를 보완하고 있습니다..."):
                    raw = feature_1(document, retry_feedback=str(validation_error))
                analysis = parse_and_validate_response(raw, document)
            # 앱에서 관리하는 내부 ID를 부여하고 연결을 함께 변환한다.
            id_map = {item["id"]: _new_id("item") for item in analysis["items"]}
            for item in analysis["items"]:
                item["id"] = id_map[item["id"]]
                item["links"] = [id_map[link] for link in item["links"]]
            st.session_state.analysis = analysis
            st.session_state.source_text = document
            st.session_state.analysis_mode = mode
            st.session_state.analysis_model_id = selected_model_id
            st.session_state.analysis_version_id = selected_version_id if selected_version else None
        except ValueError as exc:
            st.error(f"분석 결과를 검증하지 못했습니다. {exc}")
        except openai.AuthenticationError:
            st.error("Solar 인증에 실패했습니다. 실행 환경의 키 설정을 확인해 주세요.")
        except openai.RateLimitError:
            st.error("Solar 요청이 많아 잠시 대기해야 합니다. 잠시 뒤 다시 시도해 주세요.")
        except openai.APIStatusError as exc:
            status = exc.status_code
            if status >= 500:
                st.error("Solar 서비스에 일시적인 문제가 있습니다. 잠시 뒤 다시 시도해 주세요.")
            else:
                st.error(f"Solar 요청을 처리하지 못했습니다 (상태 코드 {status}). 모델과 주소 설정을 확인해 주세요.")
        except openai.APITimeoutError:
            st.error("Solar 응답 시간이 초과되었습니다. 잠시 뒤 다시 시도해 주세요.")
        except openai.APIConnectionError:
            st.error("Solar에 연결하지 못했습니다. 네트워크와 주소 설정을 확인해 주세요.")
        except Exception as exc:
            # 예외 본문을 노출하지 않아 요청/응답이나 설정값이 화면에 나타나지 않게 한다.
            st.error("Solar 분석에 실패했습니다. 연결 상태와 모델 설정을 확인한 뒤 다시 시도해 주세요.")

analysis = st.session_state.analysis
if analysis:
    _render_analysis(analysis)
    if st.session_state.source_text:
        st.markdown("#### 이 문서에 질문하기")
        st.caption("입력한 원문에서 질문과 관련된 문장을 찾아 답변합니다.")
        with st.form("document_question_form"):
            question = st.text_input(
                "질문", placeholder="예: 재고가 없으면 어떻게 처리해?"
            )
            question_submitted = st.form_submit_button("질문하기")
        if question_submitted:
            if not question.strip():
                st.info("질문을 입력해 주세요.")
            else:
                try:
                    chunks = split_document_into_chunks(st.session_state.source_text)
                    embeddings = UpstageEmbeddings(model="solar-embedding-1-large")
                    retrieved = search_similar_chunks(question, chunks, embeddings, top_k=3)
                    if not retrieved:
                        st.info("질문과 관련된 원문을 찾지 못했습니다.")
                    else:
                        context = "\n".join(
                            f"[{index}] {chunk['text']}"
                            for index, chunk in enumerate(retrieved, start=1)
                        )
                        question_prompt = ChatPromptTemplate.from_messages([
                            (
                                "system",
                                "당신은 입력 문서에 답하는 도우미다. 제공된 원문 조각만 근거로 답한다. "
                                "원문에서 확인할 수 없는 내용은 문서에 없다고 말한다. 추측하거나 외부 지식을 보태지 않는다.",
                            ),
                            ("human", "질문: {question}\n\n검색된 원문 조각:\n{context}"),
                        ])
                        answer = (question_prompt | create_chat_model(
                            model=MODEL, temperature=TEMPERATURE, max_tokens=1200
                        )).invoke({"question": question, "context": context})
                        st.session_state.rag_answer = {
                            "question": question,
                            "answer": answer.content,
                            "sources": retrieved,
                        }
                except openai.AuthenticationError:
                    st.error("Solar 인증에 실패했습니다. 실행 환경의 키 설정을 확인해 주세요.")
                except openai.RateLimitError:
                    st.error("Solar 요청이 많아 잠시 대기해야 합니다. 잠시 뒤 다시 시도해 주세요.")
                except openai.APIStatusError as exc:
                    if exc.status_code >= 500:
                        st.error("Solar 서비스에 일시적인 문제가 있습니다. 잠시 뒤 다시 시도해 주세요.")
                    else:
                        st.error(f"Solar 요청을 처리하지 못했습니다 (상태 코드 {exc.status_code}). 모델과 주소 설정을 확인해 주세요.")
                except (openai.APITimeoutError, openai.APIConnectionError):
                    st.error("Solar에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.")
                except Exception:
                    st.error("문서 질문 처리에 실패했습니다. 연결 상태와 모델 설정을 확인한 뒤 다시 시도해 주세요.")
        if st.session_state.rag_answer:
            st.markdown("**질문**")
            st.write(st.session_state.rag_answer["question"])
            st.markdown("**답변**")
            st.write(st.session_state.rag_answer["answer"])
            st.markdown("**검색된 원문**")
            for index, chunk in enumerate(st.session_state.rag_answer["sources"], start=1):
                st.caption(f"원문 {index} · {chunk['text']}")
    if analysis.get("is_relevant") and analysis.get("items"):
        if st.session_state.get("analysis_mode") == "새 업무 모델 만들기":
            if st.button("현재 결과를 새 업무 모델로 저장"):
                model = _new_model(analysis)
                st.session_state.models[model["model_id"]] = model
                st.success("새 업무 모델과 첫 버전이 저장되었습니다. 세션 안에서 다시 선택할 수 있습니다.")
        else:
            model_id = st.session_state.get("analysis_model_id")
            model = st.session_state.models.get(model_id)
            version = next((item for item in model["versions"] if item["version_id"] == st.session_state.get("analysis_version_id")), None) if model else None
            if model and version:
                rows, _ = _compare_items(version["items"], analysis["items"])
                st.subheader("기존 모델과 비교")
                approved_ids = set()
                for index, row in enumerate(rows):
                    new = row["new"]
                    old = row["old"]
                    label = new["name"] if new else old["name"]
                    with st.expander(f"{row['status']} · {label}", expanded=row["status"] in ("수정 후보", "확인 필요")):
                        if old:
                            st.markdown("**기존 상태**")
                            st.write(old.get("description", ""))
                        if new:
                            st.markdown("**제안 상태**")
                            st.write(new.get("description", ""))
                            evidence_lookup = {entry["id"]: entry for entry in analysis["evidence"]}
                            _render_evidence(new, evidence_lookup)
                        if new and row["status"] in ("추가", "수정 후보", "확인 필요"):
                            decision = st.selectbox(
                                "검토 결정", ["보류", "승인", "거절"],
                                key=f"decision_{analysis['title']}_{index}_{new['id']}",
                            )
                            if decision == "승인":
                                approved_ids.add(new["id"])
                        elif row["status"] == "유지":
                            st.caption("변경하지 않고 기존 상태를 유지합니다.")
                if st.button("선택 항목을 승인해 새 버전 저장"):
                    if not approved_ids:
                        st.info("승인된 항목은 없습니다. 보류·거절 결정은 현재 세션에 유지되며 모델은 바뀌지 않았습니다.")
                    else:
                        updated = _apply_approved(model, version, analysis, rows, approved_ids)
                        st.session_state.models[model_id] = updated
                        st.success("선택한 항목만 새 버전으로 저장했습니다. 이전 버전도 다시 선택할 수 있습니다.")
            else:
                st.warning("분석 당시의 기준 모델 버전을 찾지 못했습니다. 다시 모델을 선택하고 분석해 주세요.")
