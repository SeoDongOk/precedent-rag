"""pgvector 벡터 검색, 2-gram 키워드 검색, RRF 하이브리드."""
import os
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector

from rag.text import grams

DSN = os.environ.get("DATABASE_URL", "dbname=precedent_rag")  # .env는 rag/__init__.py가 읽음
# 이름: (모델, 컬럼, 차원, 질의 접두어, 문서 접두어). e5는 query:/passage: 접두어가 필요하고 bge-m3는 없다.
EMBEDDINGS = {
    "e5-small": ("intfloat/multilingual-e5-small", "emb", 384, "query: ", "passage: "),
    "e5-base": ("intfloat/multilingual-e5-base", "emb_e5_base", 768, "query: ", "passage: "),
    "bge-m3": ("BAAI/bge-m3", "emb_bge_m3", 1024, "", ""),
}
# 기본 40에서는 HNSW가 정확 검색 top-10의 86~92%만 찾았다. 200에서 bge-m3 98.2%, 1위 일치 100% (질문 50개)
EF_SEARCH = 200
DEFAULT_EMB = "bge-m3"  # M&A 질문 Recall@5 .687 (e5-small .636, e5-base .606, ef_search 200). 일반 질문에서는 차이 작음
RRF_K = 60
KEYWORD_WEIGHT = 0.25  # general 질문셋에서 MRR 최대(0.0~1.0 탐색), M&A 셋은 보고용으로만 사용
KEYWORD_TERMS = 12  # 질의의 희귀 2-gram만 OR. 흔한 gram까지 넣으면 거의 전 청크가 매칭돼 4.6s 걸렸다
_models: dict = {}


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    doc_id: int
    text: str


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DSN, autocommit=True)
    register_vector(conn)
    conn.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
    return conn


def embedder(name: str = DEFAULT_EMB):
    if name not in _models:
        from sentence_transformers import SentenceTransformer
        _models[name] = SentenceTransformer(EMBEDDINGS[name][0])
    return _models[name]


def embed_query(q: str, name: str = DEFAULT_EMB):
    return embedder(name).encode(EMBEDDINGS[name][3] + q, normalize_embeddings=True)


def vector_search(conn, q: str, k: int, emb: str = DEFAULT_EMB) -> list[Hit]:
    col = EMBEDDINGS[emb][1]  # 고정 목록에서만 오므로 SQL에 넣어도 안전
    rows = conn.execute(
        f"SELECT id, doc_id, text FROM chunks ORDER BY {col} <=> %s LIMIT %s",
        (embed_query(q, emb), k),
    ).fetchall()
    return [Hit(*r) for r in rows]


def keyword_search(conn, q: str, k: int) -> list[Hit]:
    toks = sorted(set(grams(q)))
    if not toks:
        return []
    rare = [w for (w,) in conn.execute(
        "SELECT word FROM gram_df WHERE word = ANY(%s) ORDER BY ndoc LIMIT %s",
        (toks, KEYWORD_TERMS))]
    if not rare:
        return []
    tsq = " | ".join(rare)  # grams()는 한글·영숫자만 내므로 tsquery 문법 문자가 없다
    rows = conn.execute(
        "SELECT id, doc_id, text FROM chunks, to_tsquery('simple', %s) q "
        "WHERE grams @@ q ORDER BY ts_rank_cd(grams, q) DESC LIMIT %s",
        (tsq, k),
    ).fetchall()
    return [Hit(*r) for r in rows]


def rrf(*ranked: list[Hit], weights: tuple[float, ...] | None = None, k: int = RRF_K) -> list[Hit]:
    """Weighted Reciprocal Rank Fusion: 목록별 weight/(k+rank) 합으로 합친다."""
    weights = weights or (1.0,) * len(ranked)
    score: dict[int, float] = {}
    by_id: dict[int, Hit] = {}
    for w, hits in zip(weights, ranked, strict=True):
        for rank, h in enumerate(hits, 1):
            score[h.chunk_id] = score.get(h.chunk_id, 0.0) + w / (k + rank)
            by_id[h.chunk_id] = h
    return [by_id[i] for i in sorted(score, key=score.__getitem__, reverse=True)]


def hybrid_search(conn, q: str, k: int, pool: int = 50, kw_weight: float | None = None,
                  emb: str = DEFAULT_EMB) -> list[Hit]:
    w = KEYWORD_WEIGHT if kw_weight is None else kw_weight
    return rrf(vector_search(conn, q, pool, emb), keyword_search(conn, q, pool), weights=(1.0, w))[:k]


def top_docs(hits: list[Hit], n: int) -> list[int]:
    """청크 순위를 판례 순위로 바꾼다(같은 판례는 첫 등장만)."""
    seen: list[int] = []
    for h in hits:
        if h.doc_id not in seen:
            seen.append(h.doc_id)
    return seen[:n]
