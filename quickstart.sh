#!/usr/bin/env bash
# clone 직후 한 번에: DB(docker) → 파이썬·kordoc 설치 → 데이터 내려받기(sha256 확인) → 적재 → 테스트.
#   ./quickstart.sh             # 판례 2,000건으로 빠르게
#   LIMIT=20000 ./quickstart.sh # 평가에 쓴 전체 2만 건(bge-m3 임베딩에 Apple M4 기준 1시간 가까이)
set -euo pipefail
cd "$(dirname "$0")"
LIMIT=${LIMIT:-2000}
PYTHON=${PYTHON:-python3.13}
DB_PORT=${DB_PORT:-5433}
REV=10429acf7e13d7ef2ea4187ffbd685490289a82c  # lbox/lbox_open 데이터셋 커밋 고정
expected_sha() {  # macOS 기본 bash 3.2에는 연관 배열이 없다
  case $1 in
    train) echo de240533cd0fe8f0147876dd6d59f1d8eeb393a619e5ab70b65571c3eb81d137 ;;
    valid) echo 658f85ecbdbf6daabb5c8097d1a1f1793ffc4c2d7427c2d23232100ed1526afb ;;
    test)  echo 5d56a3c52cc0f355712fa38d5d898e59fd287f8d6ec3cb85612fd202dc46767f ;;
  esac
}
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

for cmd in docker curl "$PYTHON"; do
  command -v "$cmd" >/dev/null || { echo "필요: $cmd" >&2; exit 1; }
done

if [ ! -f .env ]; then
  umask 077
  pw=$("$PYTHON" -c 'import secrets; print(secrets.token_hex(16))')
  printf 'GEMINI_API_KEY=\nPOSTGRES_PASSWORD=%s\nDB_PORT=%s\nDATABASE_URL=postgresql://rag:%s@127.0.0.1:%s/precedent_rag\n' \
    "$pw" "$DB_PORT" "$pw" "$DB_PORT" > .env
  echo ".env를 만들었습니다(권한 600). 답변·메모 기능을 쓰려면 GEMINI_API_KEY를 채우세요."
fi

docker compose up -d --wait

[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/pip install -q -r requirements.txt
if command -v npm >/dev/null; then npm ci --ignore-scripts --no-audit --no-fund; else echo "npm 없음: HWP·PDF·DOCX 파싱은 건너뜀(txt는 가능)"; fi

mkdir -p data
for s in train valid test; do
  f=data/sum_$s.jsonl
  if [ ! -f "$f" ]; then
    curl -fL --retry 3 -o "$f.part" "https://huggingface.co/datasets/lbox/lbox_open/resolve/$REV/summarization/$s.jsonl"
    mv "$f.part" "$f"
  fi
  [ "$(sha256 "$f")" = "$(expected_sha $s)" ] || { echo "체크섬 불일치: $f (지우고 다시 실행)" >&2; exit 1; }
done

.venv/bin/python -m scripts.ingest --limit "$LIMIT"
.venv/bin/python -m scripts.reembed bge-m3
.venv/bin/python -m pytest -q
echo "완료. 검색: .venv/bin/python -c \"from rag.search import *; print(vector_search(connect(), '영업양도 후 경업금지', 3))\""
