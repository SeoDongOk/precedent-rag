"""판결문 청킹과 키워드 검색용 2-gram 토큰화. 외부 의존성 없음."""
import re

MAX_CHARS = 500
_SENT_END = re.compile(r"(?<=[다요음함됨])\.\s+|\n+")
_WORD = re.compile(r"[가-힣]+|[A-Za-z0-9]+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_END.split(text) if s and s.strip()]


def chunk(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """문장 경계를 지키며 max_chars 이하로 묶는다. 한 문장이 더 길면 글자 수로 자른다."""
    chunks, cur = [], ""
    for s in split_sentences(text):
        while len(s) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:max_chars])
            s = s[max_chars:]
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def grams(text: str) -> list[str]:
    """한글 단어는 2-gram(조사가 붙어도 겹치도록), 영숫자는 단어 그대로."""
    out = []
    for w in _WORD.findall(text):
        if w[0] >= "가" and len(w) > 1:
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
        else:
            out.append(w.lower())
    return out


def normalize(text: str) -> str:
    """인용 대조용: 공백·따옴표 차이를 없앤다."""
    return re.sub(r"[\s'\"“”‘’]", "", text)
