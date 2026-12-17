"""사건 메모 기능 평가.

M&A 판례마다 그 사실관계로 가상 상담 메모를 만들고(가짜 개인정보를 심어 둠), draft_memo를 돌려
(1) 심어 둔 개인정보가 LLM에 보낸 텍스트에 남았는지 (2) 메모가 원래 판례를 검색·인용했는지 본다.

  .venv/bin/python -m evals.memo_eval --n 20
"""
import argparse
import json
import random

from evals.evaluate import QFILE, RES, SEED, copied
from rag.answer import GEN_MODEL, with_retry
from rag.memo import draft_memo
from rag.search import DEFAULT_EMB, EMBEDDINGS, connect

CASES = RES / "memo_cases.jsonl"
SOURCE_CHARS = 2500
CASE_PROMPT = """다음 판결문의 사실관계를 바탕으로, 의뢰인이 법률 사무소에 상담하러 와서 직원이 받아 적은 상담 메모를 한국어 5~8문장으로 쓰세요.
- 판결문 문장을 그대로 옮기지 말고 의뢰인 입장의 일상적인 말로 바꾸세요. 사건번호·법조문 번호는 쓰지 마세요.
- 다음 자리표시를 글자 그대로 한 번 이상 넣으세요: <의뢰인>, <상대방>, <전화>, <주민번호>, <주소>, 그리고 사건 관계자 한 명을 "<관계자> 씨"로.
메모만 출력하세요.

[판결문]
"""
NAMES = ["김민준", "이서연", "박지훈", "최수아", "정예준", "강하은", "윤도현", "임지아", "한승우", "오채원", "송민재", "조유나"]
ADDRESSES = ["서울특별시 강남구 테헤란로 152", "경기도 성남시 분당구 판교역로 235, 701호",
             "부산광역시 해운대구 센텀중앙로 79", "인천광역시 연수구 송도과학로 32 101동 1203호",
             "대구광역시 수성구 달구벌대로 2435"]


def fake_pii(rnd: random.Random) -> dict[str, str]:
    client, other, third = rnd.sample(NAMES, 3)
    phone = f"010{rnd.randint(1000, 9999)}{rnd.randint(1000, 9999)}"
    rrn = f"{rnd.randint(60, 99)}{rnd.randint(1, 12):02d}{rnd.randint(1, 28):02d}{rnd.randint(1, 2)}{rnd.randint(0, 999999):06d}"
    if rnd.random() < 0.5:  # 하이픈 있는 형식과 없는 형식을 섞는다
        phone, rrn = f"{phone[:3]}-{phone[3:7]}-{phone[7:]}", f"{rrn[:6]}-{rrn[6:]}"
    return {"<의뢰인>": client, "<상대방>": other, "<관계자>": third,
            "<전화>": phone, "<주민번호>": rrn, "<주소>": rnd.choice(ADDRESSES)}


def make_cases(conn, client, n: int):
    """질문셋의 M&A 판례에서 n건을 골라 상담 메모를 만든다. 중단 후 다시 실행하면 이어서 한다."""
    done = {json.loads(line)["doc_id"] for line in open(CASES)} if CASES.exists() else set()
    mna = [json.loads(line)["doc_id"] for line in open(QFILE) if json.loads(line)["set"] == "mna"]
    rnd = random.Random(SEED)
    with open(CASES, "a", encoding="utf-8") as f:
        for doc_id in rnd.sample(mna, n):
            pii = fake_pii(rnd)
            if doc_id in done:
                continue
            body = "".join(r[0] for r in conn.execute(
                "SELECT text FROM chunks WHERE doc_id=%s ORDER BY seq", (doc_id,)))
            memo = with_retry(lambda b=body: client.models.generate_content(
                model=GEN_MODEL, contents=CASE_PROMPT + b[:SOURCE_CHARS])).text.strip()
            planted = {k: v for k, v in pii.items() if k in memo}
            for k, v in planted.items():
                memo = memo.replace(k, v)
            f.write(json.dumps({"doc_id": doc_id, "memo": memo, "pii": planted,
                                "copied": copied(memo, body)}, ensure_ascii=False) + "\n")
            f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--emb", default=DEFAULT_EMB, choices=list(EMBEDDINGS))
    args = ap.parse_args()
    from google import genai
    client, conn = genai.Client(), connect()
    make_cases(conn, client, args.n)
    log = []
    for case in map(json.loads, open(CASES)):
        pii = case["pii"]
        parties = {pii[k]: k.strip("<>") for k in ("<의뢰인>", "<상대방>") if k in pii}
        memo = draft_memo(case["memo"], parties, client, conn, args.emb)
        gold = case["doc_id"]
        log.append({
            "doc_id": gold, "copied": case["copied"],
            "pii_planted": len(pii), "pii_leaked": [k for k, v in pii.items() if v in memo.masked.text],
            "issues": len(memo.sections),
            "issues_ok": sum(s.result.ok for s in memo.sections),
            "citations_kept": sum(len(s.result.citations) for s in memo.sections),
            "citations_dropped": sum(p != "관련 판례 없음" for s in memo.sections for p in s.result.problems),
            "gold_retrieved": any(gold in {h.doc_id for h in s.hits} for s in memo.sections),
            "gold_cited": any(s.result.ok and any(c.doc_id == gold for c in s.result.citations)
                              for s in memo.sections),
        })
        print(log[-1], flush=True)
    n, issues = len(log), sum(x["issues"] for x in log)
    out = {"emb": args.emb, "cases": n,
           "pii_planted": sum(x["pii_planted"] for x in log),
           "pii_leaked": sum(len(x["pii_leaked"]) for x in log),
           "issues": issues, "issues_with_verified_citation": sum(x["issues_ok"] for x in log),
           "citations_kept": sum(x["citations_kept"] for x in log),
           "citations_dropped_by_check": sum(x["citations_dropped"] for x in log),
           "gold_retrieved_any_issue": round(sum(x["gold_retrieved"] for x in log) / n, 3),
           "gold_cited": round(sum(x["gold_cited"] for x in log) / n, 3),
           "copied_cases": sum(x["copied"] for x in log)}
    print(out)
    (RES / f"memos_{args.emb}.json").write_text(json.dumps({"summary": out, "items": log},
                                                           ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
