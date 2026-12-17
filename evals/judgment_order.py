"""구조화 출력의 필드 순서가 관련 여부 판단을 바꾸는지 본다.

샘플 사례의 경업금지 쟁점(사실관계·쟁점·검색 결과 고정)에 대해, 관련 여부(relevant)를 맨 앞에 둔 스키마와
맨 뒤에 둔 스키마(현재 rag.memo.Judgment)로 같은 입력을 RUNS번씩 판단하게 한다.

  .venv/bin/python -m evals.judgment_order
"""
import json

from pydantic import BaseModel

from evals.evaluate import RES
from rag.answer import context, with_retry
from rag.memo import ISSUE_PROMPT, MEMO_MODEL, Issue, Judgment
from rag.search import connect, vector_search

RUNS = 10
TARGET = 3994  # 상법 제41조 영업양도인 경업금지의무 판례
FACTS = ("의뢰인은 10년간 운영하던 제과점을 상대방에게 양도하면서 경업금지 조항을 별도로 약정하지 않았습니다. "
         "인수 후 1년 이내에 인근에서 다시 제과점을 개업하자, 상대방은 영업 손실 배상과 폐업을 요구하는 내용증명을 발송했습니다. "
         "한편 의뢰인은 아직 인수 대금 중 5천만 원을 지급받지 못한 상태입니다.")
ISSUE = Issue(title="경업금지 약정이 없는 경우 동종 영업 금지 의무 위반 여부", query="상법 제41조 영업양도 경업금지 의무 위반")


class RelevantFirst(BaseModel):
    doc_id: int
    relevant: bool
    holding: str
    quote: str


def judge(client, schema, hits) -> dict[int, bool]:
    from google.genai import types
    resp = with_retry(lambda: client.models.generate_content(
        model=MEMO_MODEL, contents=ISSUE_PROMPT.format(facts=FACTS, issue=ISSUE.title, ctx=context(hits)),
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=list[schema], temperature=0),
    ))
    return {j.doc_id: j.relevant for j in resp.parsed or []}


def main():
    from google import genai
    client = genai.Client()
    hits = vector_search(connect(), ISSUE.query, 5)
    out = {"model": MEMO_MODEL, "issue": ISSUE.title, "retrieved": [h.doc_id for h in hits], "target": TARGET}
    for name, schema in (("relevant_first", RelevantFirst), ("relevant_last", Judgment)):
        runs = [judge(client, schema, hits) for _ in range(RUNS)]
        out[name] = {"target_relevant": sum(r.get(TARGET, False) for r in runs), "runs": RUNS,
                     "judgments": [{str(k): v for k, v in r.items()} for r in runs]}
        print(name, out[name]["target_relevant"], "/", RUNS, flush=True)
    (RES / "judgment_order.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
