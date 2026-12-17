import subprocess

import pytest

import mcp_server


@pytest.mark.parametrize("name", ["../.env", "/etc/passwd", "../../.ssh/id_rsa", "없는파일.txt"])
def test_draft_case_memo_rejects_files_outside_cases_dir(name):
    with pytest.raises(ValueError):
        mcp_server.draft_case_memo(name)


def test_search_rejects_oversized_query():
    with pytest.raises(ValueError):
        mcp_server.search_precedents("가" * (mcp_server.MAX_QUERY_CHARS + 1))


def test_verify_rejects_too_many_citations():
    from rag.answer import Citation
    with pytest.raises(ValueError):
        mcp_server.verify_citations([Citation(doc_id=1, quote="가" * 10)] * (mcp_server.MAX_CITATIONS + 1))


def test_kordoc_runs_without_secret_env(monkeypatch, tmp_path):
    from rag import memo
    seen = {}
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setattr(memo, "KORDOC", tmp_path / "kordoc")
    (tmp_path / "kordoc").touch()
    monkeypatch.setattr(memo.subprocess, "run", lambda *a, **kw: seen.update(kw) or subprocess.CompletedProcess(a, 0, "본문", ""))
    doc = tmp_path / "a.hwp"
    doc.write_bytes(b"x")
    assert memo.load_document(doc) == "본문"
    assert "GEMINI_API_KEY" not in seen["env"]


def test_memo_failure_hides_parser_output(monkeypatch, tmp_path):
    from rag import memo
    (tmp_path / "a.hwp").write_bytes(b"x")
    monkeypatch.setattr(mcp_server, "CASES_DIR", tmp_path)

    def boom(path):
        raise subprocess.CalledProcessError(1, ["kordoc"], stderr="의뢰인 홍길동 주민번호 850315-1234567")
    monkeypatch.setattr(memo, "load_document", boom)
    with pytest.raises(RuntimeError) as e:
        mcp_server.draft_case_memo("a.hwp")
    assert "홍길동" not in str(e.value)


def test_load_document_rejects_long_text(monkeypatch, tmp_path):
    from rag import memo
    monkeypatch.setattr(memo, "MAX_DOC_CHARS", 10)
    doc = tmp_path / "a.txt"
    doc.write_text("가" * 11, encoding="utf-8")
    with pytest.raises(memo.DocumentRejected):
        memo.load_document(doc)
