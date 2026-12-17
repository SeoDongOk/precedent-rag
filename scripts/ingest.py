"""LBox Open summarization 판결문을 청킹·임베딩해 PostgreSQL(pgvector)에 적재한다.

사용: .venv/bin/python -m scripts.ingest [--limit N]
"""
import argparse
import json
import time
from pathlib import Path

import psycopg

from rag.search import DSN, EMBEDDINGS, connect, embedder
from rag.text import chunk, grams

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SPLITS = ("train", "valid", "test")
BATCH = 256
BASE_EMB = "e5-small"  # schema.sql의 emb vector(384). 기본 검색 모델(bge-m3)은 reembed.py로 추가


def rows(limit: int | None):
    n = 0
    for split in SPLITS:
        for line in open(DATA / f"sum_{split}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            yield split, int(r["id"]), r["summary"], r["precedent"]
            n += 1
            if limit and n >= limit:
                return


def flush(conn, buf):
    embs = embedder(BASE_EMB).encode([EMBEDDINGS[BASE_EMB][4] + t for _, _, t in buf],
                             batch_size=64, normalize_embeddings=True)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (doc_id, seq, text, grams, emb) "
            "VALUES (%s, %s, %s, to_tsvector('simple', %s), %s) ON CONFLICT DO NOTHING",
            [(d, s, t, " ".join(grams(t)), e) for (d, s, t), e in zip(buf, embs, strict=True)],
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    with psycopg.connect(DSN, autocommit=True) as c:  # 새 DB에는 vector 타입이 없어 connect()의 등록보다 먼저
        c.execute((ROOT / "schema.sql").read_text())
    conn = connect()
    done = {r[0] for r in conn.execute("SELECT DISTINCT doc_id FROM chunks")}
    buf, ndocs, t0 = [], 0, time.time()
    for split, doc_id, summary, text in rows(args.limit):
        if doc_id in done:
            continue
        conn.execute("INSERT INTO docs VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                     (doc_id, split, summary))
        buf.extend((doc_id, i, c) for i, c in enumerate(chunk(text)))
        ndocs += 1
        if len(buf) >= BATCH:
            flush(conn, buf)
            buf = []
            print(f"{ndocs} docs, {time.time() - t0:.0f}s", flush=True)
    if buf:
        flush(conn, buf)
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_emb ON chunks USING hnsw (emb vector_cosine_ops)")
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_grams ON chunks USING gin (grams)")
    conn.execute("DROP TABLE IF EXISTS gram_df")
    conn.execute("CREATE TABLE gram_df AS SELECT word, ndoc FROM ts_stat('SELECT grams FROM chunks')")
    conn.execute("CREATE UNIQUE INDEX gram_df_word ON gram_df (word)")
    print("chunks:", conn.execute("SELECT count(*) FROM chunks").fetchone()[0],
          "docs:", conn.execute("SELECT count(*) FROM docs").fetchone()[0])


if __name__ == "__main__":
    main()
