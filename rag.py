"""문서 질문 RAG에 사용할 작은 검색 단위를 준비한다."""
import math
import re


def split_document_into_chunks(text):
    """문서를 문장과 줄 단위로 나누고 원문 위치를 함께 반환한다."""
    chunks = []
    pattern = r"[^.!?\r\n]+[.!?]?|[.!?]+"
    for match in re.finditer(pattern, text):
        chunk_text = match.group().strip()
        if not chunk_text:
            continue
        start = match.start() + len(match.group()) - len(match.group().lstrip())
        chunks.append({
            "chunk_id": f"chunk_{len(chunks) + 1}",
            "text": chunk_text,
            "start": start,
            "end": start + len(chunk_text),
        })
    return chunks


def _cosine_similarity(left, right):
    """두 임베딩 벡터의 코사인 유사도를 계산한다."""
    left_size = math.sqrt(sum(value * value for value in left))
    right_size = math.sqrt(sum(value * value for value in right))
    if left_size == 0 or right_size == 0:
        return 0.0
    dot_product = sum(a * b for a, b in zip(left, right))
    return dot_product / (left_size * right_size)


def search_similar_chunks(question, chunks, embeddings, top_k=3):
    """질문 벡터와 가까운 문서 조각을 찾아 유사도 순으로 반환한다."""
    if not question.strip() or not chunks or top_k <= 0:
        return []

    document_vectors = embeddings.embed_documents([chunk["text"] for chunk in chunks])
    question_vector = embeddings.embed_query(question)
    scored_chunks = []
    for chunk, vector in zip(chunks, document_vectors):
        scored = {**chunk, "similarity": _cosine_similarity(question_vector, vector)}
        scored_chunks.append(scored)
    return sorted(scored_chunks, key=lambda chunk: chunk["similarity"], reverse=True)[:top_k]
