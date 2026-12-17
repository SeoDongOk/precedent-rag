"""이미 적재된 청크에 다른 임베딩 모델의 벡터 컬럼을 채운다. 중단 후 다시 실행하면 이어서 한다.

사용: .venv/bin/python -m scripts.reembed e5-base
"""
import sys
import time

from rag.search import EMBEDDINGS, connect, embedder

BATCH = 256


def main(name: str):
    model, col, dim, _, doc_prefix = EMBEDDINGS[name]
    conn = connect()
    conn.execute(f"ALTER TABLE chunks ADD COLUMN IF NOT EXISTS {col} vector({dim})")
    total = conn.execute(f"SELECT count(*) FROM chunks WHERE {col} IS NULL").fetchone()[0]
    done, t0 = 0, time.time()
    while rows := conn.execute(
            f"SELECT id, text FROM chunks WHERE {col} IS NULL ORDER BY id LIMIT %s", (BATCH,)).fetchall():
        embs = embedder(name).encode([doc_prefix + t for _, t in rows], batch_size=32,
                                     normalize_embeddings=True)
        with conn.cursor() as cur:
            cur.executemany(f"UPDATE chunks SET {col} = %s WHERE id = %s",
                            [(e, i) for (i, _), e in zip(rows, embs, strict=True)])
        done += len(rows)
        print(f"{name} {done}/{total} {time.time() - t0:.0f}s", flush=True)
    conn.execute(f"CREATE INDEX IF NOT EXISTS chunks_{col} ON chunks USING hnsw ({col} vector_cosine_ops)")
    print("done", name)


if __name__ == "__main__":
    main(sys.argv[1])
