import json
import math

def load_vectors(filepath: str) -> dict:
    """
    JSON 형식의 단어 임베딩 벡터를 로드합니다.
    :param filepath: JSON 파일 경로
    :return: {단어: 벡터(list[float])}
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def dot_product(vec_a: list[float], vec_b: list[float]) -> float:
    """
    두 벡터의 내적을 계산합니다.
    """
    sum_uv = 0.0
    for u, v in zip(vec_a, vec_b):
        sum_uv += u * v

    return sum_uv
    pass

def vector_norm(vec: list[float]) -> float:
    """
    벡터의 L2 노름을 계산합니다.
    """
    # return math.sqrt(sum(v**2 for v in vec))
    norm = 0.0
    for v in vec:
        norm += v ** 2

    return math.sqrt(norm)

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    두 벡터의 코사인 유사도를 계산합니다.
    """
    numerator = dot_product(vec_a, vec_b)
    denominator = vector_norm(vec_a) * vector_norm(vec_b)
    if denominator != 0:
        return numerator / denominator

def add_vectors(vec_a: list[float], vec_b: list[float]) -> list[float]:
    """
    두 벡터의 원소별 합을 계산합니다.
    """
    # return [u + v for u, v in zip(vec_a, vec_b)]
    sum_uv = []
    for u, v in zip(vec_a, vec_b):
        sum_uv.append(u + v)

    return sum_uv

def subtract_vectors(vec_a: list[float], vec_b: list[float]) -> list[float]:
    """
    두 벡터의 원소별 차를 계산합니다.
    """
    # return [u - v for u, v in zip(vec_a, vec_b)]
    sub_uv = []
    for u, v in zip(vec_a, vec_b):
        sub_uv.append(u - v)

    return sub_uv

def most_similar(query_vec: list[float], all_vectors: dict[str, list[float]], topn: int = 5) -> list[tuple[str, float]]:
    """
    주어진 벡터에 대해 가장 유사한 단어들을 반환합니다.
    :param query_vec: 기준 벡터
    :param all_vectors: {단어: 벡터}
    :param topn: 반환할 상위 개수
    :return: [(단어, 유사도)]
    """
    similar_words = []
    for word, vec in all_vectors.items():
        similarity = cosine_similarity(query_vec, vec)
        similar_words.append((word, similarity))
    
    return sorted(similar_words, key=lambda x: x[1], reverse=True)[:topn]

def analogy(pos_words: list[str], neg_words: list[str], vectors: dict[str, list[float]], topn: int = 5) -> list[tuple[str, float]]:
    """
    아날로지 벡터 연산을 수행합니다.
    예: king - man + woman ≈ ?
    :param pos_words: 더할 단어 리스트
    :param neg_words: 뺄 단어 리스트
    :param vectors: 단어 벡터 사전
    :param topn: 반환할 상위 유사 단어 개수
    :return: [(단어, 유사도)]
    """
    try:
        result_vec = [0.0] * len(next(iter(vectors.values())))  # 초기 벡터 크기
    except StopIteration:
        raise ValueError("입력된 벡터 사전이 비어 있습니다.")

    for word in pos_words:
        if word not in vectors:
            raise KeyError(f"'{word}' 단어가 벡터 사전에 없습니다.")
        result_vec = add_vectors(result_vec, vectors[word])

    for word in neg_words:
        if word not in vectors:
            raise KeyError(f"'{word}' 단어가 벡터 사전에 없습니다.")
        result_vec = subtract_vectors(result_vec, vectors[word])

    # 아날로지에 사용된 단어들은 결과에서 제외
    exclude = set(pos_words + neg_words)
    filtered = {w: v for w, v in vectors.items() if w not in exclude}

    return most_similar(result_vec, filtered, topn=topn)
