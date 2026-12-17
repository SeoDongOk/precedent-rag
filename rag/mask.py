"""LLM에 보내기 전에 사건 문서의 개인정보를 가명으로 바꾸고, 결과는 로컬에서만 되돌린다.

가리는 것: 주민등록번호, 전화번호, 이메일, 계좌 등 10자리 이상 번호(하이픈 유무 무관), 도로명·지번 주소,
사건 정보로 받은 당사자 이름, 호칭(씨·님·대표 등)이 붙은 이름.
못 가리는 것: 당사자 목록에 없고 호칭도 없는 이름. 호칭 앞 일반 단어("이전 사장")를 이름으로 보고 더 가리기도 한다 (README 한계 참고).
"""
import re
from dataclasses import dataclass

SURNAMES = "김이박최정강조윤장임한오서신권황안송전홍유고문양손배백허남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예봉경사부가복태목형피두감음빈동온호범좌갈"
TITLES = "씨|님|변호사|대표이사|대표|사장|이사|과장|부장|팀장|대리|실장|기자|의원"
SIDO = "서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|충청북도|충청남도|전북|전남|전라북도|전라남도|경북|경남|경상북도|경상남도|제주"

RRN = re.compile(r"(?<!\d)\d{6}\s?-?\s?[1-8]\d{6}(?!\d)")
PHONE = re.compile(r"(?<!\d)0\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
LONG_NUM = re.compile(r"(?<![\d-])\d{2,6}(?:-\d{2,8}){2,4}(?![\d-])")
BARE_NUM = re.compile(r"(?<!\d)\d{10,16}(?!\d)")  # 하이픈 없는 계좌·카드 번호
MIN_NUM_DIGITS = 10  # 이보다 짧은 하이픈 숫자(날짜 2020-01-15 등)는 그대로 둔다
ADDRESS = re.compile(
    rf"(?:{SIDO})[가-힣]*\s+(?:[가-힣]+(?:시|군|구)\s+){{1,2}}"
    r"[가-힣0-9]+(?:로|길|동|읍|면|리)(?:\s*\d+(?:-\d+)?(?:번길\s*\d+(?:-\d+)?)?)?"
    r"(?:\s*,?\s*\d+동\s*\d+호|\s*,?\s*\d+호)?")
TITLE_WORDS = set(TITLES.split("|"))  # "사장님"의 "사장"처럼 호칭 자체는 이름이 아님
TITLED_NAME = re.compile(rf"(?<![가-힣])[{SURNAMES}][가-힣]{{1,2}}(?=\s?(?:{TITLES}))")
MAX_PARTIES = 20
MIN_NAME_LEN, MAX_NAME_LEN = 2, 30
MAX_ROLE_LEN = 20
ROLE_RE = re.compile(rf"[가-힣A-Za-z0-9]{{1,{MAX_ROLE_LEN}}}")


@dataclass(frozen=True)
class Masked:
    text: str
    mapping: dict[str, str]  # 가명 → 원래 값. 로컬에만 둔다


def check_parties(parties: dict[str, str]) -> None:
    """빈 이름은 replace("")로 모든 글자 사이에 가명을 끼워 넣고, 역할은 가명 [역할]에 그대로 들어가므로 막는다."""
    if len(parties) > MAX_PARTIES:
        raise ValueError(f"당사자는 {MAX_PARTIES}명까지입니다")
    for name, role in parties.items():
        if not MIN_NAME_LEN <= len(name.strip()) <= MAX_NAME_LEN or name != name.strip():
            raise ValueError(f"이름은 앞뒤 공백 없이 {MIN_NAME_LEN}~{MAX_NAME_LEN}자: {name!r}")
        if not ROLE_RE.fullmatch(role):
            raise ValueError(f"역할은 한글·영문·숫자 {MAX_ROLE_LEN}자 이내: {role!r}")


def mask(text: str, parties: dict[str, str] | None = None) -> Masked:
    """parties: {"홍길동": "의뢰인", ...}. 같은 값은 문서 안에서 늘 같은 가명이 된다."""
    mapping: dict[str, str] = {}
    seen: dict[str, str] = {}
    counts: dict[str, int] = {}

    def alias(value: str, label: str, numbered: bool = True) -> str:
        if value not in seen:
            counts[label] = counts.get(label, 0) + 1
            seen[value] = f"[{label}{counts[label] if numbered else ''}]"
            mapping[seen[value]] = value
        return seen[value]

    parties = parties or {}
    check_parties(parties)
    roles = list(parties.values())
    for name, role in sorted(parties.items(), key=lambda p: -len(p[0])):
        text = text.replace(name, alias(name, role, numbered=roles.count(role) > 1))
    text = RRN.sub(lambda m: alias(m.group(), "주민번호"), text)
    text = PHONE.sub(lambda m: alias(m.group(), "전화"), text)
    text = EMAIL.sub(lambda m: alias(m.group(), "이메일"), text)
    text = LONG_NUM.sub(lambda m: alias(m.group(), "번호")
                        if sum(c.isdigit() for c in m.group()) >= MIN_NUM_DIGITS else m.group(), text)
    text = BARE_NUM.sub(lambda m: alias(m.group(), "번호"), text)
    text = ADDRESS.sub(lambda m: alias(m.group(), "주소"), text)
    text = TITLED_NAME.sub(lambda m: m.group() if m.group() in TITLE_WORDS else alias(m.group(), "인물"), text)
    return Masked(text, mapping)


def unmask(text: str, mapping: dict[str, str]) -> str:
    for alias_, value in mapping.items():
        text = text.replace(alias_, value)
    return text
