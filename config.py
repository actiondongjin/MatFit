"""
속성 정의. 모든 스크립트가 이 파일 하나를 읽는다.

속성을 추가하려면 여기에만 항목을 넣으면 된다.
나머지 스크립트는 자동으로 따라간다.

두 종류가 있다.
  양극 속성 (BIPOLAR)  −2 ~ +2 로 점수를 매길 수 있는 축.
                        레시피 강도 − 사용자 기준선 모델이 그대로 적용된다.
  사건 속성 (EVENT)     대체 식재료처럼 '일어났는가 / 성공했는가'를 보는 것.
                        05_substitution.py 가 따로 다룬다.
"""

import re
import warnings

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────
# 양극 속성
#
#   high      : 이 축에서 '강하다'를 뜻하는 형용사들
#   noun      : 그 강도를 가리키는 명사들
#   exclude   : 형용사 뒤에 오면 무시할 단어 (sweet potato, hot water 같은 오탐 방지)
#   extra     : 이 속성에만 있는 특수 표현 (정규식, 점수)
#   validate  : 외부 검증에 쓸 레시피 메타 컬럼 (없으면 None)
# ─────────────────────────────────────────────────────────────
BIPOLAR = {
    "spicy": {
        "ko": "맵기", "low": "안 매움", "high_ko": "매움",
        "high": r"spicy|spicier|fiery|peppery|hot",
        "noun": r"heat|spice|spiciness|kick",
        "exclude": r"water|oven|pan|dog|sauce|plate|dish|out of|off the|from the|air|day|weather|mess",
        "extra": [
            (r"\b(bland|tasteless|no\s+heat|zero\s+heat)\b", -2),
            (r"\b(mild(?:ly)?)\b", -1),
            (r"\b(burn(?:ed|ing|t)?\s+my\s+(?:mouth|tongue|throat)|blew\s+my\s+head)\b", 2),
        ],
        "solo": None,  # spicy 단독은 칭찬일 수도 있어 허용 안 함
        "validate": ("has_spicy", "매운 재료 유무(0/1)"),
    },
    "sweet": {
        "ko": "단맛", "low": "덜 닮", "high_ko": "닮",
        "high": r"sweet|sugary|sweeter|cloying",
        "noun": r"sweetness|sugar",
        "exclude": r"potato|potatoes|onion|onions|corn|pepper|peppers|peas|rice|bread|tooth|spot|chili",
        "extra": [
            (r"\b(sickly\s+sweet|too\s+much\s+sugar|sugar\s+bomb)\b", 2),
            (r"\b(not\s+sweet\s+enough|needs?\s+more\s+sugar|barely\s+sweet)\b", -2),
        ],
        "solo": (r"cloying", 2),
        "validate": ("sugar_pdv", "당류 PDV"),
    },
    "salty": {
        "ko": "짠맛", "low": "싱거움", "high_ko": "짬",
        "high": r"salty|saltier|briny",
        "noun": r"salt|saltiness|sodium",
        "exclude": r"water|air|dog",
        "extra": [
            (r"\b(too\s+much\s+salt|salt\s+bomb|inedibly\s+salty)\b", 2),
            (r"\b(under\s*-?\s*seasoned|needs?\s+(?:more\s+)?salt|no\s+flavor)\b", -2),
        ],
        "solo": None,  # 'salty' 단독은 "sweet and salty" 같은 묘사에도 쓰여 제외
        "validate": ("sodium_pdv", "나트륨 PDV"),
    },
    "sour": {
        "ko": "신맛", "low": "밋밋함", "high_ko": "시큼함",
        "high": r"sour|tart|tangy|acidic|vinegary|puckery",
        "noun": r"acidity|tartness|tang",
        "exclude": r"cream|dough|milk",
        "extra": [
            (r"\b(too\s+much\s+(?:lemon|vinegar|lime))\b", 2),
            (r"\b(needs?\s+(?:more\s+)?(?:acid|lemon|lime|vinegar))\b", -2),
        ],
        "solo": (r"vinegary|puckery", 2),
        "validate": None,
    },
    "bitter": {
        "ko": "쓴맛", "low": "안 씀", "high_ko": "씀",
        "high": r"bitter|acrid|harsh",
        "noun": r"bitterness",
        "exclude": r"end|cold|winter|chocolate|greens|orange|melon|lemon|bitters|sweet",
        "extra": [
            (r"\b(burnt\s+taste|tasted?\s+burnt)\b", 2),
        ],
        "solo": (r"bitter|acrid", 2),
        "validate": None,
    },
    "rich": {
        "ko": "기름짐", "low": "담백함", "high_ko": "느끼함",
        "high": r"greasy|oily|heavy|rich|fatty",
        "noun": r"grease|richness",
        "exclude": r"flavor|in flavor|cream of",
        "extra": [
            (r"\b(too\s+much\s+(?:butter|oil|cream|fat))\b", 2),
            (r"\b(dry\s+and\s+lean|light\s+and\s+fresh|not\s+heavy)\b", -1),
        ],
        "solo": (r"greasy|oily", 2),
        "validate": ("fat_pdv", "지방 PDV"),
    },
    "difficulty": {
        "ko": "체감 난이도", "low": "쉬움", "high_ko": "어려움",
        "high": r"difficult|complicated|tricky|fiddly|finicky|involved|laborious",
        "noun": r"difficulty|hassle",
        "exclude": r"",
        "extra": [
            # 조리 경험 축은 JAR이 아니라 체감 강도: easy·simple 도 그대로 점수를 준다
            (r"\b(?:much\s+|way\s+|so\s+much\s+)(?:easier|simpler)\s+than\s+(?:i\s+)?(?:expected|thought|it\s+looks)\b", -2),
            (r"\b(?:easier|simpler)\s+than\s+(?:i\s+)?(?:expected|thought|it\s+looks)\b", -1),
            (r"\b(?:much\s+|way\s+)(?:harder|more\s+difficult|trickier)\s+than\s+(?:i\s+)?(?:expected|thought)\b", 2),
            (r"\b(?:harder|more\s+difficult|trickier)\s+than\s+(?:i\s+)?(?:expected|thought)\b", 1),
            (r"\b(beginner|first\s+time\s+cook)\w*\s+\w*\s*(friendly|can)\b", -1),
            (r"\b(took\s+(?:me\s+)?several\s+tries|messed\s+(?:it\s+)?up|failed\s+twice)\b", 2),
            (r"\b(a\s+lot\s+of\s+(?:steps|work|prep)|way\s+too\s+many\s+steps)\b", 2),
            (r"\b(?:not\s+(?:that\s+|very\s+)?(?:easy|simple))\b", 1),
            (r"\b(?:so|super|very|really|incredibly|ridiculously|extremely)\s+(?:easy|simple)\b", -2),
            (r"\b(?:easy|simple|easy\s+to\s+(?:make|prepare)|no\s+fuss|fuss\s*-?\s*free)\b", -1),
        ],
        "solo": (r"fiddly|finicky|laborious", 2),
        "validate": ("n_steps", "조리 단계 수"),
    },
    "time": {
        "ko": "체감 조리시간", "low": "금방", "high_ko": "오래 걸림",
        "high": r"slow|lengthy|time\s*-?\s*consuming",
        "noun": r"",
        "exclude": r"cooker|cooking method",
        "extra": [
            (r"\b(took\s+(?:much\s+|way\s+|far\s+)?longer|longer\s+than\s+(?:stated|listed|the\s+recipe))\b", 2),
            (r"\b(all\s+(?:day|afternoon)|hours\s+longer|forever\s+to\s+(?:cook|make))\b", 2),
            # 체감 강도: quick·fast 도 그대로 점수를 준다
            (r"\b(?:quicker|faster|less\s+time)\s+than\s+(?:i\s+)?(?:expected|thought)\b", -1),
            (r"\btook\s+(?:a\s+(?:bit|little)|slightly|somewhat)\s+longer\b", 1),
            (r"\b(much\s+faster\s+than|faster\s+than\s+(?:stated|listed)|ready\s+before)\b", -2),
            (r"\b(?:so|super|very|really|incredibly)\s+(?:quick|fast)|in\s+no\s+time|in\s+minutes\b", -2),
            (r"\b(?:quick|fast)\b(?!\s+(?:food|bread))", -1),
        ],
        "solo": (r"time\s*-?\s*consuming", 2),
        "validate": ("minutes", "표기 조리시간"),
    },
    "dryness": {
        # 수분감 축: 촉촉함과 바삭함을 한 축으로 본다 (물기 많음 −  ↔  + 마름·딱딱함)
        "ko": "촉촉함", "low": "질척함·눅눅함", "high_ko": "퍽퍽함·딱딱함",
        "high": r"dry|dried\s+out|crumbly|parched",
        "noun": r"dryness",
        "exclude": r"wine|rub|ingredients|goods|mix|yeast|milk|measuring",
        "extra": [
            (r"\b(soggy|watery|soupy|runny|mushy\s+and\s+wet|too\s+much\s+liquid|not\s+crisp(?:y)?\s+at\s+all)\b", -2),
            (r"\b(not\s+(?:very\s+|quite\s+)?crisp(?:y)?(?:\s+enough)?|limp|could\s+(?:have\s+)?be(?:en)?\s+crisp(?:i|e)r)\b", -1),
            (r"\b(too\s+crisp(?:y)?|overly\s+crisp(?:y)?|hard\s+as\s+a\s+rock|rock\s+hard)\b", 2),
            (r"\b((?:nice|nicely|perfectly|wonderfully|very|so)\s+(?:and\s+)?crisp(?:y)?|crispy|crunchy|crisp)\b", 0),
            (r"\b(a\s+(?:bit|little)\s+(?:wet|loose))\b", -1),
            (r"\b(moist|juicy|tender\s+and\s+moist|perfectly\s+moist)\b", 0),
            (r"\b(bone\s*-?\s*dry|like\s+cardboard|sawdust)\b", 2),
        ],
        "solo": (r"crumbly|dried\s+out", 2),
        "validate": None,
    },
    "toughness": {
        "ko": "질김", "low": "물컹함", "high_ko": "질김",
        "high": r"tough|chewy|rubbery|stringy|leathery",
        "noun": r"toughness",
        "exclude": r"crowd|customer",
        "extra": [
            (r"\b(mushy|falling\s+apart|disintegrated|pasty|gluey)\b", -2),
            (r"\b(fall\s*-?\s*apart\s+tender|melt\s+in\s+your\s+mouth|fork\s*-?\s*tender)\b", -1),
            (r"\b(could\s*n[o']?t\s+cut\s+(?:it|through)|like\s+shoe\s+leather)\b", 2),
        ],
        "solo": (r"tough|rubbery|stringy|leathery", 2),
        "validate": None,
    },
}


def build_patterns(key):
    """속성 하나의 규칙 목록을 만든다. 위에 있는 것이 먼저 적용된다.

    순서가 중요하다. 'not too sweet' 이 'too sweet' 보다 먼저 검사돼야
    +2 가 아니라 -1 이 된다.
    """
    a = BIPOLAR[key]
    H = a["high"]
    N = a["noun"]
    ex = a["exclude"]
    # 형용사 뒤에 오면 무시할 단어들 (sweet potato 등)
    guard = rf"(?!\s+(?:{ex}))" if ex else ""
    A = rf"(?:{H}){guard}"

    pats = []

    # ── 부정이 먼저 ──────────────────────────────────────────
    pats.append((rf"\bnot\s+(?:\w+\s+){{0,2}}{A}\s+(?:at\s+all|enough)\b", -2))
    pats.append((rf"\b(?:needed?|could\s+use|wanted|add\s+more|needs)\s+"
                 rf"(?:a\s+bit\s+|a\s+little\s+|some\s+|much\s+)?more\s+"
                 rf"(?:{N}|{H})\b" if N else
                 rf"\b(?:needed?|could\s+use|wanted)\s+more\s+(?:{H})\b", -2))
    # JAR: "not too sweet / not overly salty" 는 대개 칭찬 → 딱 좋음(0)
    pats.append((rf"\b(?:not|isn'?t|wasn'?t|aren'?t)\s+(?:too|overly)\s+{A}\b", 0))
    # "not very / not that spicy" 는 기대보다 약했다는 묘사 → 약간 약함(−1)
    pats.append((rf"\b(?:not|isn'?t|wasn'?t|aren'?t)\s+"
                 rf"(?:very|that|super|all\s+that)\s+{A}\b", -1))
    pats.append((rf"\b(?:hardly|barely|scarcely)\s+{A}\b", -2))

    # ── 속성별 특수 표현 ────────────────────────────────────
    pats.extend(a["extra"])

    # ── 강함 ────────────────────────────────────────────────
    # JAR: "a bit / a little too spicy" 는 약간 과함(+1), "way too" 는 너무 과함(+2)
    pats.append((rf"\b(?:a\s+(?:bit|little|tad|touch)|slightly|just\s+a\s+(?:bit|little))\s+too\s+{A}\b", 1))
    pats.append((rf"\b(?:way|far|much)\s+too\s+{A}\b", 2))
    pats.append((rf"\btoo\s+{A}\b", 2))
    pats.append((rf"\b(?:overly|overwhelmingly|excessively)\s+{A}\b", 2))
    if N:
        pats.append((rf"\b(?:cut|cut\s+back|reduce[d]?|halve[d]?|tone[d]?\s+down)"
                     rf"(?:\s+on)?\s+the\s+(?:{N})\b", 2))

    # ── 적당 ────────────────────────────────────────────────
    if N:
        pats.append((rf"\b(?:perfect|perfectly|just\s+the\s+right|nice|good|great|balanced|"
                     rf"right)\s+(?:amount\s+of\s+)?(?:{N})\b", 0))
    pats.append((rf"\b{A}\s+enough\b", 0))

    # ── 약함 ────────────────────────────────────────────────
    # JAR: "pleasantly / nicely spicy" 는 만족 표현 → 딱 좋음(0)
    pats.append((rf"\b(?:pleasantly|nicely|perfectly)\s+{A}\b", 0))
    pats.append((rf"\b(?:a\s+(?:bit|little|touch)|slightly|lightly|faintly)\s+{A}\b", 1))

    # ── 단독 매칭: 그 자체로 방향이 분명한 결함 표현만 ──────
    # 'spicy' 처럼 칭찬일 수도 있는 말은 여기 넣지 않는다.
    # 포괄 규칙을 무분별하게 넣으면 한 점수로 쏠린다.
    solo = a.get("solo")
    if solo:
        pats.append((rf"\b(?:{solo[0]})\b{guard}", solo[1]))

    return [(re.compile(p, re.I), s) for p, s in pats]


PATTERNS = {k: build_patterns(k) for k in BIPOLAR}

# 리뷰가 이 속성을 언급했는지 판단하는 1차 필터 (빠른 선별용)
# 리뷰가 이 속성을 언급했는지 판단하는 1차 필터.
# 단어 경계(\b)가 없으면 preheat·wheat 가 heat 로, photo 가 hot 으로 잡힌다.
MENTION = {}
for k, a in BIPOLAR.items():
    words = [a["high"]] + ([a["noun"]] if a["noun"] else [])
    alts = [rf"\b(?:{w})\b" for w in words] + [p for p, _ in a["extra"]]
    MENTION[k] = re.compile("|".join(f"(?:{x})" for x in alts), re.I)


def score_review(text, key):
    """리뷰 한 건에서 속성 하나의 점수를 뽑는다. 못 뽑으면 None.

    그 속성을 실제로 언급한 리뷰에만 점수를 준다. 이 가드가 없으면
    한 리뷰 안의 다른 속성 표현이 엉뚱한 축에 점수를 남긴다.
    """
    if not MENTION[key].search(text):
        return None
    for rx, s in PATTERNS[key]:
        if rx.search(text):
            return s
    return None


# ─────────────────────────────────────────────────────────────
# 사건 속성 · 대체 식재료
# ─────────────────────────────────────────────────────────────
SUB_TRIGGER = re.compile(
    r"\b(substitut\w*|instead\s+of|in\s+place\s+of|rather\s+than|swapp?\w*|"
    r"subbed|replac\w*|didn'?t\s+have|did\s+not\s+have)\b", re.I)

# 대체 문장 패턴. (정규식, 방향)
#   방향 "to_from" : 첫 캡처가 새로 쓴 재료, 둘째가 원래 재료
#   방향 "from_to" : 첫 캡처가 원래 재료, 둘째가 새로 쓴 재료
# 문장 형태마다 재료의 순서가 반대라서 구분해야 한다.
#   "used oil instead of butter"      → 오일이 새 재료
#   "replaced the butter with oil"    → 버터가 원래 재료
_SPAN = r"([^.,;!?()]{1,40}?)"
_SPAN_END = r"([^.,;!?()]{1,40})"
SUB_PATTERNS = [
    # instead of Y, I used X
    (re.compile(rf"\binstead\s+of\s+(?:the\s+|using\s+)?{_SPAN},?\s+i\s+"
                rf"(?:used|added|went\s+with|subbed|substituted)\s+{_SPAN_END}", re.I), "from_to"),
    # didn't have Y so I used X
    (re.compile(rf"\b(?:didn'?t|did\s+not)\s+have\s+(?:any\s+)?{_SPAN},?\s+so\s+(?:i\s+)?"
                rf"(?:used|added|subbed|substituted|went\s+with)\s+{_SPAN_END}", re.I), "from_to"),
    # replaced Y with X
    (re.compile(rf"\breplac\w*\s+(?:the\s+)?{_SPAN}\s+with\s+{_SPAN_END}", re.I), "from_to"),
    # swapped (out) Y for/with X
    (re.compile(rf"\bswapp?\w*\s+(?:out\s+)?(?:the\s+)?{_SPAN}\s+(?:for|with)\s+{_SPAN_END}", re.I), "from_to"),
    # substituted / subbed X for Y
    (re.compile(rf"\b(?:substitut\w*|subbed)\s+(?:in\s+)?{_SPAN}\s+for\s+(?:the\s+)?{_SPAN_END}", re.I), "to_from"),
    # used X instead of / in place of / rather than Y
    (re.compile(rf"\b(?:used|use|using|added|subbed(?:\s+in)?|substituted|tried|went\s+with)\s+"
                rf"{_SPAN}\s+(?:instead\s+of|in\s+place\s+of|rather\s+than)\s+(?:the\s+)?{_SPAN_END}", re.I), "to_from"),
    # X instead of Y (주어 없는 짧은 형태, 마지막 수단)
    (re.compile(rf"{_SPAN}\s+(?:instead\s+of|in\s+place\s+of)\s+(?:the\s+)?{_SPAN_END}", re.I), "to_from"),
]

# 결과 판정. 실패와 부분을 먼저 본다.
#   "worked but not quite the same" 은 부분이고,
#   "didn't work" 가 'work' 때문에 성공으로 잡히면 안 된다.
SUB_SUCCESS = [
    (re.compile(r"\b(did\s*n[o']?t\s+work|does\s*n[o']?t\s+work|was\s+a\s+mistake|"
                r"would\s*n[o']?t\s+(?:do\s+that\s+|recommend\s+(?:that|it)\s+)?again|"
                r"ruined|not\s+as\s+good|missing\s+something|stick\s+(?:with|to)\s+the\s+original|"
                r"next\s+time\s+i'?ll\s+use\s+(?:the\s+)?(?:real|regular|original)|"
                r"turned\s+out\s+(?:bad|badly|awful|terrible|gummy|flat)|"
                r"too\s+(?:dry|runny|thin|dense)\s+because|bad\s+idea)\b", re.I), "fail"),
    (re.compile(r"\b(not\s+quite\s+the\s+same|slightly\s+different|a\s+(?:little|bit)\s+(?:off|different)|"
                r"changed\s+the\s+(?:texture|taste|flavor)|was\s+(?:ok|okay)|"
                r"worked\s+(?:ok|okay)|next\s+time\s+i'?ll\s+(?:try|use))\b", re.I), "partial"),
    (re.compile(r"\b(worked\s+(?:out\s+)?(?:great|well|perfectly|fine|beautifully|nicely|wonderfully)|"
                r"worked\b|turned\s+out\s+(?:great|well|perfectly|delicious|fine|wonderful|fantastic)|"
                r"no\s+one\s+(?:could\s+tell|noticed|knew)|could\s*n[o']?t\s+tell|just\s+as\s+good|"
                r"no\s+difference|came\s+out\s+(?:great|perfect|delicious|fine)|"
                r"(?:was|is)\s+a\s+(?:great|good|nice)\s+(?:sub|substitut\w*|swap|replacement))\b", re.I), "success"),
]

# 대체 대상으로 흔히 등장하는 재료 (규칙 모드의 재료 인식용)
SUB_ITEMS = [
    "butter", "unsalted butter", "oil", "olive oil", "vegetable oil", "canola oil",
    "coconut oil", "margarine", "shortening", "lard",
    "milk", "whole milk", "skim milk", "buttermilk", "cream", "heavy cream",
    "half and half", "sour cream", "yogurt", "greek yogurt", "plain yogurt",
    "almond milk", "soy milk", "oat milk", "coconut milk", "evaporated milk",
    "egg", "eggs", "egg whites", "egg beaters", "flaxseed", "applesauce",
    "sugar", "white sugar", "brown sugar", "powdered sugar", "honey",
    "maple syrup", "agave", "stevia", "splenda", "molasses",
    "flour", "all purpose flour", "whole wheat flour", "almond flour",
    "gluten free flour", "cake flour", "bread flour", "cornstarch", "oats",
    "cheese", "cheddar", "parmesan", "mozzarella", "cream cheese", "ricotta",
    "cottage cheese", "feta", "swiss",
    "chicken", "chicken breast", "chicken thighs", "beef", "ground beef",
    "pork", "turkey", "ground turkey", "sausage", "bacon", "ham", "shrimp",
    "tofu", "beans", "black beans", "lentils", "chickpeas",
    "wine", "white wine", "red wine", "chicken broth", "vegetable broth",
    "beef broth", "stock", "water",
    "lemon juice", "lime juice", "vinegar", "cilantro", "parsley", "basil",
    "garlic powder", "fresh garlic", "onion", "shallots", "rice", "pasta",
    "noodles", "quinoa", "bread crumbs", "panko", "crackers",
]
SUB_ITEM_RE = re.compile(
    r"\b(" + "|".join(sorted(SUB_ITEMS, key=len, reverse=True)) + r")\b", re.I)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _item_in(span):
    """구절 안의 첫 재료 이름. 같은 위치에서는 긴 이름이 우선한다.

    "milk with lemon juice" → milk  (가장 긴 것을 고르면 lemon juice 가 된다)
    "unsweetened almond milk" → almond milk
    """
    m = SUB_ITEM_RE.search(span or "")
    return m.group(1).lower() if m else None


def _canon(x):
    """같은 재료의 표기 차이를 맞춘다. eggs → egg"""
    return {"eggs": "egg"}.get(x, x)


def detect_substitution(text):
    """대체 문장을 찾아 (원래 재료, 새 재료, 결과)를 뽑는다. 없으면 None.

    이전 버전의 문제 두 가지를 고쳤다.
      1. 리뷰 어디서든 재료 두 개를 집던 것 → 대체 문장 안에서만 잡는다
      2. 리뷰 어디든 'turned out great' 가 있으면 성공이던 것
         → 대체 문장과 바로 다음 문장에서만 결과를 판정한다
    """
    if not SUB_TRIGGER.search(text):
        return None
    sents = [x for x in _SENT_SPLIT.split(text) if x.strip()]
    for i, sent in enumerate(sents):
        if not SUB_TRIGGER.search(sent):
            continue
        for rx, direction in SUB_PATTERNS:
            m = rx.search(sent)
            if not m:
                continue
            a, b = _item_in(m.group(1)), _item_in(m.group(2))
            if not a or not b:
                continue
            new, old = (a, b) if direction == "to_from" else (b, a)
            new, old = _canon(new), _canon(old)
            if new == old:
                continue

            # 결과: 대체 문장(대체 표현 이후) + 다음 문장. 앞 문장의 칭찬은 보지 않는다.
            # m.end() 부터 보면 안 된다. 재료 구절 캡처가 "butter and it worked
            # great" 처럼 뒤를 삼켜서 결과 문구가 빠진다.
            window = sent[m.start():] + " " + (sents[i + 1] if i + 1 < len(sents) else "")
            outcome = None
            for orx, tag in SUB_SUCCESS:
                if orx.search(window):
                    outcome = tag
                    break
            return {"sub_from": old, "sub_to": new, "sub_outcome": outcome}
    return None


# ─────────────────────────────────────────────────────────────
KEYS = list(BIPOLAR.keys())

# 축 분류. 맵기는 미각이 아니라 통각이고, 기름짐은 맛이 아니라 풍미·질감이다.
CATEGORY = {
    "기본 맛": ["sweet", "salty", "sour", "bitter"],
    "자극": ["spicy"],
    "풍미·질감": ["rich", "dryness", "toughness"],
    "조리 경험": ["difficulty", "time"],
}
CATEGORY_OF = {k: c for c, ks in CATEGORY.items() for k in ks}

# 객관 지표: 레시피 데이터에 이미 있는 수치. 추정이 필요 없다.
OBJECTIVE = {
    "calories":   {"ko": "칼로리", "column": "calories",   "unit": "kcal"},
    "sugar_pdv":  {"ko": "당류",   "column": "sugar_pdv",  "unit": "% 권장량"},
    "sodium_pdv": {"ko": "나트륨", "column": "sodium_pdv", "unit": "% 권장량"},
    "fat_pdv":    {"ko": "지방",   "column": "fat_pdv",    "unit": "% 권장량"},
}

# ─────────────────────────────────────────────────────────────
# JAR(Just-About-Right) 기준 문구 — 사람 채점 가이드와 LLM 프롬프트가 같이 쓴다
#   맛·식감 축: 리뷰어가 '원한 세기' 대비 (−2 너무 부족 … 0 딱 좋음 … +2 너무 과함)
#   조리 경험 축(난이도·조리시간): 리뷰어의 '예상' 대비 (같은 5점 모양, 0 = 예상대로)
#   (−2 영문, 0 영문, +2 영문, −2 한글, 0 한글, +2 한글)
# ─────────────────────────────────────────────────────────────
JAR_ANCHORS = {
    "spicy":      ("far too mild, wanted much more heat", "heat was just right", "far too spicy for them",
                   "너무 안 매워 아쉬움", "맵기가 딱 좋음", "너무 매움"),
    "sweet":      ("not nearly sweet enough", "sweetness just right", "far too sweet",
                   "너무 안 달아 아쉬움", "단맛이 딱 좋음", "너무 닮"),
    "salty":      ("badly under-salted, bland", "seasoning just right", "far too salty",
                   "너무 싱거움", "간이 딱 좋음", "너무 짬"),
    "sour":       ("flat, badly needed acid", "tang just right", "far too sour or tangy",
                   "너무 밋밋해 신맛이 필요", "신맛이 딱 좋음", "너무 심"),
    "bitter":     ("wanted more bitterness (rare: coffee, greens)", "bitterness fine, not a problem", "unpleasantly bitter",
                   "쓴맛이 더 있었으면(드묾)", "쓴맛이 문제없음", "너무 씀"),
    "rich":       ("far too lean or light, wanted richer", "richness just right", "far too greasy or heavy",
                   "너무 담백해 아쉬움", "기름진 정도가 딱 좋음", "너무 느끼함"),
    # 조리 경험 2축은 JAR이 아니라 체감 강도 (−2 아주 쉬움/빠름 … 0 보통 … +2 아주 어려움/오래)
    "difficulty": ("very easy, super simple", "average difficulty", "very hard, many fiddly steps",
                   "아주 쉬움 (so easy, super simple)", "보통", "아주 어려움 (손이 많이 감)"),
    "time":       ("very quick, ready in no time", "average, about as stated", "took very long, forever",
                   "아주 빠름 (so quick)", "보통·표기대로", "아주 오래 걸림"),
    "dryness":    ("far too wet, soggy, watery, or not crisp at all", "moisture or crispness just right (moist cake, crispy crust)",
                   "far too dry, hard or over-crisp",
                   "너무 질척·눅눅함(물기 많음, 안 바삭함)", "촉촉함·바삭함 딱 좋음", "너무 퍽퍽·딱딱함(마름, 과하게 바삭)"),
    "toughness":  ("far too mushy, falling apart", "texture just right, tender", "far too tough or rubbery",
                   "너무 부드러움(흐물흐물)", "부드럽고 딱 좋음", "너무 질김"),
}

JAR_RULES_EN = """Use the Just-About-Right (JAR) scale, judged from the REVIEWER's own point of view:
  -2 far too little · -1 a little too little · 0 just right · +1 a little too much · +2 far too much
difficulty and time are NOT JAR: rate the perceived level itself
  (-2 very easy / very quick, -1 easy / quick, 0 average, +1 somewhat hard / long, +2 very hard / very long).
  "simple and delicious" = difficulty -1. "super easy" = difficulty -2. "quick weeknight meal" = time -1.
Rate relative to what the reviewer wanted, not the absolute intensity:
  "nicely spicy, perfect" = spicy 0. "a bit too spicy for my kids" = spicy 1.
  "not spicy at all, needed more heat" = spicy -2. "my mouth was on fire" = spicy 2.
  "not too sweet, just right" = sweet 0.
If the review only describes an intensity with no judgment ("it is spicy"), use null.
Use null when the review does not comment on that axis. Never guess."""


def jar_prompt():
    """LLM 프롬프트에 넣을 축별 JAR 기준."""
    lines = [JAR_RULES_EN, "", "Axes (−2 … 0 … +2):"]
    for k in KEYS:
        a = JAR_ANCHORS[k]
        lines.append(f"  {k:<11} -2 {a[0]} … 0 {a[1]} … +2 {a[2]}")
    return "\n".join(lines)


def jar_guide_ko():
    """사람 채점자용 한글 기준표."""
    lines = ["JAR 5점 채점 기준 (소비자 관능검사 표준 척도)",
             "  −2 너무 부족 · −1 약간 부족 · 0 딱 좋음 · +1 약간 과함 · +2 너무 과함",
             "  리뷰어 본인이 '원한 정도' 대비로 고른다.",
             "  단, 난이도·조리시간은 JAR이 아닌 체감 강도: −2 아주 쉬움/빠름 · −1 쉬움/빠름(simple, easy, quick) · 0 보통 · +1 좀 어려움/오래 · +2 아주 어려움/오래",
             "  세기만 묘사하고 좋고 나쁨이 없으면(예: '매운 편이다') 빈칸.",
             "  그 축을 언급하지 않으면 빈칸. 추측하지 않는다.",
             "",
             f"{'축':<10}{'−2':<22}{'0':<20}+2"]
    for k in KEYS:
        a = JAR_ANCHORS[k]
        lines.append(f"{ko(k):<10}{a[3]:<22}{a[4]:<20}{a[5]}")
    lines += ["",
              "예시",
              '  "nicely spicy, perfect"              → 맵기 0',
              '  "a bit too spicy for my kids"        → 맵기 +1',
              '  "not spicy at all, needed more heat" → 맵기 −2',
              '  "not too sweet"                      → 단맛 0',
              '  "took twice as long as it said"      → 조리시간 +2',
              "",
              "재료 칸: 리뷰에 나온 재료를 원문 그대로, 세미콜론(;)으로 구분"]
    return "\n".join(lines)


# 학습 모델의 출력 클래스. 0 번은 '언급 없음'
CLASSES = [None, -2, -1, 0, 1, 2]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}


def ko(key):
    return BIPOLAR[key]["ko"]


def josa(word, pair="이/가"):
    """한글 받침에 따라 조사를 고른다. '단맛가' 같은 오류 방지."""
    a, b = pair.split("/")
    ch = word.strip()[-1] if word.strip() else ""
    if "가" <= ch <= "힣":
        return a if (ord(ch) - 0xAC00) % 28 else b
    return b


# ─────────────────────────────────────────────────────────────
# 병렬 라벨링 작업 단위
# ─────────────────────────────────────────────────────────────
def label_chunk(texts):
    """청크 하나를 라벨링한다. 병렬 작업자가 이 함수를 실행한다.

    config.py 에 두는 이유: Windows 는 작업자를 새 프로세스로 띄우기 때문에
    함수가 import 가능한 모듈 안에 있어야 한다.

    규칙을 우선순위의 역순으로 덮어쓰면 '먼저 걸린 규칙이 이긴다'는
    원래 동작이 그대로 유지된다.
    """
    warnings.filterwarnings("ignore", message="This pattern is interpreted")
    text = pd.Series(texts).astype(str)
    out = pd.DataFrame(index=text.index)

    for k in KEYS:
        mention = text.str.contains(MENTION[k])
        sub = text[mention]
        score = pd.Series(np.nan, index=sub.index)
        for rx, sc in reversed(PATTERNS[k]):
            score[sub.str.contains(rx)] = sc
        col = pd.Series(np.nan, index=text.index)
        col[score.index] = score
        out[k] = col

    # 대체 식재료: 문장 구조를 봐야 해서 트리거가 있는 리뷰만 골라 한 건씩 처리
    for c in ("sub_outcome", "sub_from", "sub_to"):
        out[c] = pd.Series(None, index=text.index, dtype=object)
    trig = text.str.contains(SUB_TRIGGER)
    for idx, t in text[trig].items():
        r = detect_substitution(t)
        if r:
            out.at[idx, "sub_from"] = r["sub_from"]
            out.at[idx, "sub_to"] = r["sub_to"]
            out.at[idx, "sub_outcome"] = r["sub_outcome"]
    return out
