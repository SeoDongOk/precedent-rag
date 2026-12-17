"""평가: 질문셋 생성 → 검색 지표(Recall@k, MRR, 지연) → 답변 근거 검사 통과율.

  .venv/bin/python -m evals.evaluate questions   # Gemini로 요지를 질문형으로 바꿈 (GEMINI_API_KEY)
  .venv/bin/python -m evals.evaluate retrieval   # 벡터 / 키워드 / 하이브리드 비교
  .venv/bin/python -m evals.evaluate answers --n 50
"""
import argparse
import json
import random
import statistics
import time
from functools import partial
from pathlib import Path

from rag.search import EMBEDDINGS, connect, hybrid_search, keyword_search, top_docs, vector_search
from rag.text import normalize

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
QFILE = RES / "questions.jsonl"
MNA_KW = ("영업양도", "합병", "주식양수", "양수도", "인수합병", "주주총회")
N_PER_SET = 100
COPY_WINDOW = 12  # 질문에 원문 12자 이상이 그대로 있으면 베낀 질문으로 보고 제외
SEED = 7

Q_PROMPT = """다음은 한 판례의 요지입니다. 이 판례를 찾고 싶은 의뢰인이 변호사에게 물어볼 법한 질문을 한국어 한두 문장으로 쓰세요.
- 요지의 문장을 그대로 옮기지 말고 일상적인 표현으로 바꾸세요.
- 사건번호·법조문 번호는 쓰지 마세요.
질문만 출력하세요.

[요지]
{s}"""



def copied(q: str, src: str) -> bool:
    nq, ns = normalize(q), normalize(src)
    return any(nq[i:i + COPY_WINDOW] in ns for i in range(len(nq) - COPY_WINDOW + 1))


def pick_docs(conn):
    rows = conn.execute("SELECT doc_id, summary FROM docs ORDER BY doc_id").fetchall()
    rnd = random.Random(SEED)
    mna = [r for r in rows if any(k in r[1] for k in MNA_KW)]
    rest = [r for r in rows if r not in mna]
    return {"mna": rnd.sample(mna, min(N_PER_SET, len(mna))),
            "general": rnd.sample(rest, N_PER_SET)}


def cmd_questions(_):
    from google import genai

    from rag.answer import GEN_MODEL, with_retry
    client, conn = genai.Client(), connect()
    RES.mkdir(exist_ok=True)
    done = {json.loads(line)["doc_id"] for line in open(QFILE)} if QFILE.exists() else set()
    with open(QFILE, "a", encoding="utf-8") as f:
        for name, docs in pick_docs(conn).items():
            for doc_id, summary in docs:
                if doc_id in done:
                    continue
                q = with_retry(lambda s=summary: client.models.generate_content(
                    model=GEN_MODEL, contents=Q_PROMPT.format(s=s))).text.strip()
                body = "".join(r[0] for r in conn.execute(
                    "SELECT text FROM chunks WHERE doc_id=%s ORDER BY seq", (doc_id,)))
                f.write(json.dumps({"set": name, "doc_id": doc_id, "question": q,
                                    "summary": summary,
                                    "copied": copied(q, summary + body)}, ensure_ascii=False) + "\n")
                f.flush()
    print("questions:", sum(1 for _ in open(QFILE)))


def metrics(conn, items, search, field):
    r1 = r5 = mrr = 0.0
    lat = []
    for it in items:
        t = time.perf_counter()
        docs = top_docs(search(conn, it[field], 50), 10)
        lat.append((time.perf_counter() - t) * 1000)
        rank = docs.index(it["doc_id"]) + 1 if it["doc_id"] in docs else None
        r1 += rank == 1
        r5 += bool(rank and rank <= 5)
        mrr += 1 / rank if rank else 0
    n = len(items)
    return {"n": n, "recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3),
            "mrr@10": round(mrr / n, 3), "latency_ms_p50": round(statistics.median(lat), 1)}


def available_embeddings(conn) -> list[str]:
    cols = {r[0] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name='chunks'")}
    filled = []
    for name, (_, col, *_rest) in EMBEDDINGS.items():
        if col in cols and not conn.execute(f"SELECT 1 FROM chunks WHERE {col} IS NULL LIMIT 1").fetchone():
            filled.append(name)
    return filled


def cmd_retrieval(_):
    conn = connect()
    items = [json.loads(line) for line in open(QFILE)]
    runs = [("keyword", keyword_search)]
    for e in available_embeddings(conn):
        runs += [(f"vector:{e}", partial(vector_search, emb=e)), (f"hybrid:{e}", partial(hybrid_search, emb=e))]
    out = {}
    for field in ("question", "summary"):  # summary(원문 요지)는 키워드에 유리한 참고 지표
        for s in ("mna", "general"):
            sub = [i for i in items if i["set"] == s and not (field == "question" and i["copied"])]
            for name, fn in runs:
                key = f"{field}/{s}/{name}"
                out[key] = metrics(conn, sub, fn, field)
                print(key, out[key], flush=True)
    (RES / "retrieval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def cmd_answers(args):
    from google import genai

    from rag.answer import check, generate
    client, conn = genai.Client(), connect()
    items = [json.loads(line) for line in open(QFILE) if not json.loads(line)["copied"]]
    items = random.Random(SEED).sample(items, min(args.n, len(items)))
    log = []
    for it in items:
        hits = (partial(hybrid_search, emb=args.emb) if args.hybrid else partial(vector_search, emb=args.emb))(
            conn, it["question"], 5)
        c = check(generate(it["question"], hits, client, args.model), hits)
        abstained = c.problems == ["인용 없음"]
        log.append({"doc_id": it["doc_id"], "ok": c.ok, "abstained": abstained,
                    "caught": not c.ok and not abstained,
                    "gold_retrieved": it["doc_id"] in {h.doc_id for h in hits},
                    "gold_cited": c.ok and any(x.doc_id == it["doc_id"] for x in c.citations),
                    "problems": c.problems})
    n = len(items)
    rate = lambda key: round(sum(x[key] for x in log) / n, 3)  # noqa: E731
    cited = [x for x in log if not x["abstained"]]
    out = {"retrieval": f"{'hybrid' if args.hybrid else 'vector'}:{args.emb}", "model": args.model, "n": n,
           "passed": rate("ok"), "abstained": rate("abstained"), "caught_by_check": rate("caught"),
           "caught_among_cited": round(sum(x["caught"] for x in cited) / len(cited), 3) if cited else None,
           "gold_retrieved@5": rate("gold_retrieved"), "gold_cited": rate("gold_cited")}
    print(out)
    (RES / f"answers_{out['retrieval'].replace(':', '_')}_{args.model}.json").write_text(json.dumps({"summary": out, "items": log},
                                                 ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["questions", "retrieval", "answers"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--emb", default="bge-m3", choices=list(EMBEDDINGS))
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    a = ap.parse_args()
    {"questions": cmd_questions, "retrieval": cmd_retrieval, "answers": cmd_answers}[a.cmd](a)
