from rag.answer import Citation, Draft, check
from rag.search import Hit, rrf, top_docs
from rag.text import chunk, grams

HITS = [Hit(1, 100, "영업양도인은 동일한 특별시·광역시·시·군에서 10년간 동종영업을 하지 못한다."),
        Hit(2, 200, "합병계약서에는 존속회사의 정관 변경 사항을 적어야 한다.")]


def test_chunk_respects_max_and_keeps_all_text():
    text = "가나다라마바사입니다. " * 100
    cs = chunk(text, max_chars=50)
    assert all(len(c) <= 50 for c in cs)
    assert sum(c.count("가나다") for c in cs) == 100


def test_chunk_splits_overlong_sentence():
    assert [len(c) for c in chunk("가" * 120, max_chars=50)] == [50, 50, 20]


def test_grams_bigram_hangul_and_lower_ascii():
    assert grams("영업양도 ABC") == ["영업", "업양", "양도", "abc"]


def test_rrf_rewards_items_ranked_in_both_lists():
    a, b, c = Hit(1, 1, ""), Hit(2, 2, ""), Hit(3, 3, "")
    assert [h.chunk_id for h in rrf([a, b], [c, b])][0] == 2


def test_top_docs_dedups_by_doc():
    assert top_docs([Hit(1, 9, ""), Hit(2, 9, ""), Hit(3, 8, "")], 5) == [9, 8]


def test_check_passes_verbatim_quote_with_whitespace_diff():
    d = Draft(answer="10년", citations=[Citation(doc_id=100, quote="10년간  동종영업을 하지 못한다")])
    assert check(d, HITS).ok


def test_check_rejects_paraphrased_quote():
    d = Draft(answer="x", citations=[Citation(doc_id=100, quote="10년 동안 같은 영업을 할 수 없다")])
    assert check(d, HITS).problems == ["100: 인용 문장이 원문에 없음"]


def test_check_rejects_doc_not_in_results():
    d = Draft(answer="x", citations=[Citation(doc_id=999, quote="존속회사의 정관 변경 사항")])
    assert check(d, HITS).problems == ["999: 검색 결과에 없는 판례"]


def test_check_rejects_answer_without_citations():
    assert not check(Draft(answer="x", citations=[]), HITS).ok


def test_copied_flags_question_reusing_12_chars_of_source():
    from evals.evaluate import copied
    src = "타인의 토지상에 권원 없이 식재한 수목의 소유권은 토지소유자에게 귀속한다."
    assert copied("권원 없이 식재한 수목의 소유권은 누구 것인가요?", src)
    assert not copied("남의 땅에 몰래 심은 나무의 감을 따면 범죄인가요?", src)


def test_with_retry_retries_503_then_succeeds(monkeypatch):
    from google.genai import errors

    import rag.answer as a
    monkeypatch.setattr(a.time, "sleep", lambda s: None)
    monkeypatch.setattr(a, "MIN_INTERVAL_S", 0)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})
        return "ok"
    assert a.with_retry(flaky) == "ok" and len(calls) == 3


def test_with_retry_does_not_retry_400(monkeypatch):
    import pytest
    from google.genai import errors

    import rag.answer as a
    monkeypatch.setattr(a, "MIN_INTERVAL_S", 0)
    calls = []

    def bad():
        calls.append(1)
        raise errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}})
    with pytest.raises(errors.ClientError):
        a.with_retry(bad)
    assert len(calls) == 1


def test_weighted_rrf_zero_weight_keeps_first_list_order():
    a, b, c = Hit(1, 1, ""), Hit(2, 2, ""), Hit(3, 3, "")
    assert [h.chunk_id for h in rrf([a, b], [c, b], weights=(1.0, 0.0))][:2] == [1, 2]


def test_memo_keeps_verified_citations_and_drops_fabricated_ones():
    from rag.memo import Judgment, keep_verified
    hits = [Hit(1, 10, "영업양도인은 동종 영업을 하지 못한다고 보아야 한다."), Hit(2, 20, "다른 판례 본문입니다.")]
    r = keep_verified([
        Judgment(doc_id=10, relevant=True, holding="경업금지", quote="영업양도인은 동종 영업을 하지 못한다"),
        Judgment(doc_id=20, relevant=True, holding="지어낸 인용", quote="원문에 없는 문장을 인용한다"),
        Judgment(doc_id=30, relevant=False, holding="무관", quote="무관"),
    ], hits)
    assert r.ok and [c.doc_id for c in r.citations] == [10]
    assert r.problems == ["20: 인용 문장이 원문에 없음"]


def test_memo_issue_is_empty_when_no_precedent_is_relevant():
    from rag.memo import Judgment, keep_verified
    r = keep_verified([Judgment(doc_id=10, relevant=False, holding="", quote="")], [Hit(1, 10, "본문")])
    assert not r.ok and r.problems == ["관련 판례 없음"]
