"""HNSW 근사 검색이 정확 검색 top-10을 얼마나 되찾는지(재현율). 정확 검색은 식에 +0을 붙여 인덱스를 못 쓰게 한다.

  .venv/bin/python -m evals.ann_recall
"""
import json

from evals.evaluate import QFILE, RES
from rag.search import EMBEDDINGS, connect, embed_query

EF_VALUES = (40, 100, 200, 400)
TOP = 10
SAMPLE_EVERY = 4  # 질문 200개 중 50개


def top_ids(conn, sql: str, emb) -> list[int]:
    return [r[0] for r in conn.execute(sql, (emb, TOP))]


def main():
    qs = [json.loads(line)["question"] for line in open(QFILE)][::SAMPLE_EVERY]
    conn = connect()
    out = []
    for name, (_, col, *_rest) in EMBEDDINGS.items():  # col은 고정 목록에서만 온다
        embs = [embed_query(q, name) for q in qs]
        exact = [top_ids(conn, f"SELECT id FROM chunks ORDER BY ({col} <=> %s) + 0 LIMIT %s", e) for e in embs]
        for ef in EF_VALUES:
            conn.execute(f"SET hnsw.ef_search = {ef}")
            approx = [top_ids(conn, f"SELECT id FROM chunks ORDER BY {col} <=> %s LIMIT %s", e) for e in embs]
            recall = sum(len(set(a) & set(x)) for a, x in zip(approx, exact, strict=True)) / (TOP * len(qs))
            top1 = sum(a[:1] == x[:1] for a, x in zip(approx, exact, strict=True)) / len(qs)
            out.append({"emb": name, "ef_search": ef, f"recall@{TOP}": round(recall, 3), "top1_same": round(top1, 2)})
            print(out[-1], flush=True)
    conn.close()
    (RES / "ann_recall.json").write_text(json.dumps({"questions": len(qs), "rows": out}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
