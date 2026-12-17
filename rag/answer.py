"""검색 결과로 Gemini 답변을 만들고, 인용 근거를 코드로 검사한다."""
import time
from dataclasses import dataclass

from pydantic import BaseModel

from rag.search import Hit
from rag.text import normalize

GEN_MODEL = "gemini-3.5-flash-lite"
MIN_QUOTE = 10
RETRIES = 5
RETRY_STATUS = {429, 500, 503}
MIN_INTERVAL_S = 4.5  # 무료 등급 분당 15회 한도에 맞춘 고정 간격. 유료 키면 줄인다
RATE_LIMIT_WAIT_S = 35
_last_call = 0.0

PROMPT = """당신은 한국 판례 검색 보조자입니다. 아래 [자료]만 근거로 질문에 답하세요.
- 각 주장마다 근거가 된 자료의 doc_id와, 그 자료에서 **글자 그대로 복사한** 문장 일부(quote, 10~150자)를 citations에 넣으세요.
- 자료로 답할 수 없으면 answer에 "자료에서 근거를 찾지 못했습니다."라고 쓰고 citations는 비워 두세요.

[질문]
{q}

[자료]
{ctx}"""


class Citation(BaseModel):
    doc_id: int
    quote: str


class Draft(BaseModel):
    answer: str
    citations: list[Citation]


@dataclass(frozen=True)
class Checked:
    answer: str
    citations: list[Citation]
    ok: bool
    problems: list[str]


def context(hits: list[Hit]) -> str:
    return "\n\n".join(f"(doc_id={h.doc_id})\n{h.text}" for h in hits)


def check(draft: Draft, hits: list[Hit]) -> Checked:
    """인용마다 doc_id가 검색 결과에 있고 quote가 그 판례 청크에 그대로 있는지 본다."""
    texts: dict[int, str] = {}
    for h in hits:
        texts[h.doc_id] = texts.get(h.doc_id, "") + normalize(h.text)
    problems = []
    if not draft.citations:
        problems.append("인용 없음")
    for c in draft.citations:
        q = normalize(c.quote)
        if c.doc_id not in texts:
            problems.append(f"{c.doc_id}: 검색 결과에 없는 판례")
        elif len(q) < MIN_QUOTE:
            problems.append(f"{c.doc_id}: 인용이 너무 짧음")
        elif q not in texts[c.doc_id]:
            problems.append(f"{c.doc_id}: 인용 문장이 원문에 없음")
    return Checked(draft.answer, draft.citations, not problems, problems)


def with_retry(fn):
    """호출 간격을 MIN_INTERVAL_S 이상 두고, 429는 35초·5xx는 1, 2, 4, 8초 쉰 뒤 다시 부른다.
    그 밖의 오류와 마지막 실패는 그대로 올린다."""
    global _last_call
    from google.genai import errors
    for i in range(RETRIES):
        wait = _last_call + MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            return fn()
        except errors.APIError as e:
            if e.code not in RETRY_STATUS or i == RETRIES - 1:
                raise
            time.sleep(RATE_LIMIT_WAIT_S if e.code == 429 else 2 ** i)


def generate(q: str, hits: list[Hit], client=None, model: str = GEN_MODEL) -> Draft:
    from google import genai
    from google.genai import types
    client = client or genai.Client()  # GEMINI_API_KEY 환경변수
    resp = with_retry(lambda: client.models.generate_content(
        model=model,
        contents=PROMPT.format(q=q, ctx=context(hits)),
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=Draft, temperature=0),
    ))
    return resp.parsed


def answer(q: str, hits: list[Hit], client=None) -> Checked:
    """검사를 통과하지 못한 답변은 내보내지 않는다."""
    c = check(generate(q, hits, client), hits)
    if c.ok:
        return c
    return Checked("근거를 확인하지 못해 답변을 보류합니다.", [], False, c.problems)
