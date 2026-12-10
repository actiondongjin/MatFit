"""
웹 데모용 AI 도우미 (demo_app.py 가 불러 씀)

  ① 조건 해석   "당뇨가 있고 땅콩 알레르기, 간식으로 머핀" → 식이 제약 · 알레르기 · 메뉴
  ② 레시피 소개  영어 레시피 → 한글 이름 · 한 줄 요약 · 이 사용자에게 추천한 이유
  ③ 조리 단계   영어 단계 → 한국어
  ④ 음식 사진   레시피 이름 · 재료로 AI 이미지 생성 (Food.com 데이터에는 사진이 없음)

API 키가 없으면 ①②는 규칙으로, ④는 그림 대신 아이콘으로 대체해서 데모는 그대로 돈다.
키는 .env 에만:   OPENAI_API_KEY=...        (코드·채팅에 붙여넣지 말 것)
모델 바꾸기:      AI_MODEL=gpt-5.4-mini    IMAGE_MODEL=gpt-image-1-mini   (.env 에 추가)

결과는 out/ai_cache/ 에 저장해서 같은 레시피는 다시 부르지 않는다 (비용 · 속도).
"""

import base64
import hashlib
import io
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

CACHE_DIR = "out/ai_cache"
IMG_DIR = os.path.join(CACHE_DIR, "img")
_lock = threading.Lock()


# ── 설정 ───────────────────────────────────────────────────
def load_env():
    if os.path.exists(".env"):
        for line in open(".env", encoding="utf-8", errors="replace"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
TEXT_MODEL = os.environ.get("AI_MODEL", "gpt-5.4-mini")
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "gpt-image-1-mini")
# 앞 모델이 없거나 은퇴했으면 다음 것으로 (gpt-image-1 은 2026-10 은퇴 예정이었음)
IMAGE_FALLBACKS = [IMAGE_MODEL] + [m for m in ("gpt-image-1-mini", "gpt-image-1.5", "gpt-image-2.5") if m != IMAGE_MODEL]
_client = None
LAST_ERROR = {"text": None, "image": None}


def client():
    global _client
    if _client is None and os.environ.get("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            _client = OpenAI()
        except Exception as e:  # 패키지 없음 등
            LAST_ERROR["text"] = str(e)
    return _client


def ai_on():
    return client() is not None


# ── 캐시 ───────────────────────────────────────────────────
def _cache_path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name + ".json")


def _load(name):
    p = _cache_path(name)
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save(name, d):
    with _lock:
        cur = _load(name)
        cur.update(d)
        json.dump(cur, open(_cache_path(name), "w", encoding="utf-8"), ensure_ascii=False, indent=0)


def _chat_json(system, user):
    """JSON 하나를 돌려받는다. 실패하면 None."""
    c = client()
    if c is None:
        return None
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for kw in ({"response_format": {"type": "json_object"}}, {}):
        try:
            r = c.chat.completions.create(model=TEXT_MODEL, messages=msgs, **kw)
            txt = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", txt, re.S)
            return json.loads(m.group(0)) if m else None
        except Exception as e:
            LAST_ERROR["text"] = f"{type(e).__name__}: {str(e)[:200]}"
    return None


# ── ① 조건 해석 ────────────────────────────────────────────
DIETS = ["저염", "저당", "다이어트"]
DIET_RULES = {
    "저당": r"당뇨|혈당|저당|당\s*(?:을|를)?\s*줄|설탕\s*(?:을|를)?\s*줄|당류|단\s*(?:거|것|음식)\s*(?:을|를)?\s*(?:줄|피|조심)|인슐린",
    "저염": r"고혈압|혈압|저염|싱겁게|짜지\s*않|나트륨|신장|염분|소금\s*(?:을|를)?\s*줄|짠\s*(?:거|것|음식)\s*(?:을|를)?\s*(?:줄|피|조심)",
    "다이어트": r"다이어트|살\s*(?:을|를)?\s*(?:빼|뺄|찌)|체중|칼로리|감량|가볍게|저열량",
}
ALLERGY_CTX = r"알레르기|알러지|못\s*먹|빼고|빼줘|빼 줘|없이|제외|안\s*먹|피해"
ALLERGY_WORDS = {   # 13번의 ALLERGENS 키 → 사용자가 쓸 법한 말
    "땅콩": ["땅콩"], "견과류": ["견과", "아몬드", "호두", "캐슈", "피칸"], "우유": ["우유", "유제품", "치즈", "버터"],
    "달걀": ["달걀", "계란"], "밀(글루텐)": ["밀가루", "글루텐", "밀 ", "밀이"], "대두": ["대두", "콩", "두부"],
    "갑각류·조개": ["갑각류", "조개", "새우", "게 ", "랍스터"], "생선": ["생선"], "참깨": ["참깨", "깨 "],
}
KO_MENU = {   # 긴 말부터 확인
    "치즈케이크": "cheesecake", "바나나빵": "banana bread", "바나나 브레드": "banana bread", "고구마": "sweet potato",
    "아이스크림": "ice cream", "팬케이크": "pancake", "그래놀라": "granola", "라자냐": "lasagna", "미트볼": "meatball",
    "브라우니": "brownie", "스테이크": "steak", "샌드위치": "sandwich", "오트밀": "oatmeal", "스무디": "smoothie",
    "오믈렛": "omelet", "볶음밥": "fried rice", "머핀": "muffin", "쿠키": "cookie", "케이크": "cake", "와플": "waffle",
    "타르트": "tart", "푸딩": "pudding", "파이": "pie", "치킨": "chicken", "닭": "chicken", "카레": "curry",
    "커리": "curry", "소고기": "beef", "돼지고기": "pork", "새우": "shrimp", "파스타": "pasta", "스튜": "stew",
    "수프": "soup", "스프": "soup", "샐러드": "salad", "국수": "noodle", "연어": "salmon", "참치": "tuna",
    "두부": "tofu", "피자": "pizza", "버거": "burger", "타코": "taco", "감자": "potato", "칠리": "chili",
    "빵": "bread", "죽": "porridge",
}
TAG_RULES = {"디저트": r"디저트|후식", "메인": r"메인|저녁\s*식사|주요리", "아침": r"아침\s*(?:식사|메뉴)"}


def rule_parse(text, allergen_keys):
    t = " " + text + " "
    diets = [d for d in DIETS if re.search(DIET_RULES[d], t)]
    allergens = []
    if re.search(ALLERGY_CTX, t):
        for k in allergen_keys:
            if any(re.search(rf"(?<![가-힣]){re.escape(w)}", t) for w in ALLERGY_WORDS.get(k, [k])):
                allergens.append(k)
    query = ""
    for ko in sorted(KO_MENU, key=len, reverse=True):
        if ko in t:
            # 알레르기로 뺀 재료 이름(새우·두부 등)은 메뉴로 보지 않는다
            hit = re.search(rf"{re.escape(ko)}\s*(?:{ALLERGY_CTX})", t)
            if not hit:
                query = KO_MENU[ko]
                break
    if not query:
        en = [w for w in re.findall(r"[a-zA-Z]{3,}", text) if w.lower() not in {"and", "the", "with", "for"}]
        query = " ".join(en[:2]).lower()
    tag = next((k for k, rx in TAG_RULES.items() if re.search(rx, t)), "전체")
    return {"diets": diets, "allergens": allergens, "avoid": [], "query": query, "tag": tag, "limits": {},
            "summary": "", "source": "규칙"}


PARSE_SYS = """You turn a Korean (or English) request for a recipe into search conditions for a Food.com recipe recommender.
Return ONLY a JSON object with these keys:
  "diets": subset of ["저염","저당","다이어트"]  — 저염 for high blood pressure / kidney / less salt; 저당 for diabetes / blood sugar / less sugar; 다이어트 for weight loss / calories.
  "allergens": subset of ALLERGENS (given below) the user must avoid.
  "avoid": other ingredients to exclude, in simple English (e.g. ["mushroom"]). [] if none.
  "query": ONE simple English dish word or two that would appear in a recipe NAME (e.g. "muffin", "chicken", "banana bread"). "" if no dish was named.
  "tag": one of TAGS only if the user clearly asked for that kind of dish, else "전체".
  "limits": optional numbers the user stated per serving: {"sodium_mg":..,"sugar_g":..,"kcal":..}; {} if none.
  "summary": one short Korean sentence restating what you understood, friendly, no medical claims.
"""


def parse_request(text, allergen_keys, tag_keys):
    text = (text or "").strip()
    if not text:
        return None
    base = rule_parse(text, allergen_keys)
    out = _chat_json(PARSE_SYS + f"\nALLERGENS = {allergen_keys}\nTAGS = {tag_keys}", text)
    if not out:
        base["summary"] = _rule_summary(base)
        return base
    res = {
        "diets": [d for d in out.get("diets", []) if d in DIETS],
        "allergens": [a for a in out.get("allergens", []) if a in allergen_keys],
        "avoid": [str(a).lower() for a in out.get("avoid", []) if str(a).strip()][:5],
        "query": str(out.get("query", "") or "").lower().strip()[:30],
        "tag": out.get("tag") if out.get("tag") in tag_keys else "전체",
        "limits": {k: float(v) for k, v in (out.get("limits") or {}).items()
                   if k in ("sodium_mg", "sugar_g", "kcal") and isinstance(v, (int, float))},
        "summary": str(out.get("summary", ""))[:200], "source": "AI",
    }
    if not res["summary"]:
        res["summary"] = _rule_summary(res)
    return res


def _rule_summary(p):
    bits = []
    if p["diets"]:
        bits.append(" · ".join(p["diets"]))
    if p["allergens"] or p["avoid"]:
        bits.append(", ".join(p["allergens"] + p["avoid"]) + " 제외")
    bits.append(f"'{p['query']}' 레시피" if p["query"] else "모든 메뉴")
    return " / ".join(bits) + "로 찾아볼게요."


# ── ② 레시피 소개 (한글 이름 · 한 줄 요약 · 추천 이유) ─────────────
DESC_SYS = """You write short Korean blurbs for recipe cards in a diet-aware recipe app.
For each recipe you get: id, English name, short description, main ingredients, minutes, and FACTS about why it was recommended.
Return ONLY JSON: {"items":[{"id":<id>,"ko_name":"<natural Korean dish name, short>","summary":"<one Korean sentence: what the dish is like, texture/flavor, max 45 chars>","why":"<one Korean sentence explaining why it fits THIS user, using only the FACTS, max 60 chars>"}]}
Never invent numbers. No medical claims. Friendly 해요체."""


def _fallback_item(r):
    name = r["name"].strip().title()
    d0 = r.get("description") or ""
    d0 = "" if str(d0).lower() == "nan" else str(d0)
    desc = re.split(r"(?<=[.!?])\s", d0.strip())[0][:80]
    summary = desc if desc else f"재료 {r.get('n_ing', '?')}가지 · {r.get('minutes', '?')}분이면 만들 수 있어요"
    return {"ko_name": name, "summary": summary, "why": " · ".join(r.get("facts", [])[:2])}


def describe(recipes, context_key=""):
    """recipes: [{id,name,description,ingredients,minutes,n_ing,facts:[..]}] → {id: {ko_name,summary,why}}"""
    names = _load("names")          # 한글 이름 · 요약은 레시피마다 고정 → 캐시
    whys = _load("whys")            # 추천 이유는 조건마다 다름 → (레시피, 조건) 으로 캐시
    out, todo = {}, []
    for r in recipes:
        k = str(r["id"])
        wk = k + "|" + hashlib.md5(("|".join(r.get("facts", [])) + context_key).encode()).hexdigest()[:10]
        if k in names and wk in whys:
            out[r["id"]] = {**names[k], "why": whys[wk]}
        else:
            todo.append((r, wk))
    if todo and ai_on():
        payload = [{"id": r["id"], "name": r["name"], "description": (r.get("description") or "")[:300],
                    "ingredients": r.get("ingredients", [])[:10], "minutes": r.get("minutes"),
                    "facts": r.get("facts", [])} for r, _ in todo]
        res = _chat_json(DESC_SYS, json.dumps(payload, ensure_ascii=False))
        got = {}
        for it in (res or {}).get("items", []):
            try:
                got[int(it["id"])] = it
            except Exception:
                pass
        new_names, new_whys = {}, {}
        for r, wk in todo:
            it = got.get(int(r["id"]))
            if it and it.get("ko_name"):
                new_names[str(r["id"])] = {"ko_name": it["ko_name"], "summary": it.get("summary", "")}
                new_whys[wk] = it.get("why", "")
                out[r["id"]] = {**new_names[str(r["id"])], "why": new_whys[wk]}
        if new_names:
            _save("names", new_names)
            _save("whys", new_whys)
    for r, _ in todo:
        if r["id"] not in out:
            out[r["id"]] = _fallback_item(r)
    return out


# ── ③ 조리 단계 번역 ─────────────────────────────────────────
STEPS_SYS = """Translate these English recipe steps into natural, concise Korean (해요체).
Keep numbers and units. Return ONLY JSON: {"steps": ["...", "..."]} with the same number of steps."""


def translate_steps(rid, steps):
    cache = _load("steps")
    if str(rid) in cache:
        return cache[str(rid)]
    if not ai_on() or not steps:
        return None
    res = _chat_json(STEPS_SYS, json.dumps(steps, ensure_ascii=False))
    ko = (res or {}).get("steps")
    if isinstance(ko, list) and ko:
        _save("steps", {str(rid): ko})
        return ko
    return None


# ── ④ 음식 사진 (AI 생성) ───────────────────────────────────
def image_path(rid):
    p = os.path.join(IMG_DIR, f"{rid}.jpg")
    return p if os.path.exists(p) else None


def generate_image(rid, name, ingredients):
    if image_path(rid):
        return image_path(rid)
    c = client()
    if c is None:
        return None
    os.makedirs(IMG_DIR, exist_ok=True)
    prompt = (f"Appetizing overhead food photograph of homemade '{name}', made with "
              f"{', '.join(ingredients[:6])}. Natural daylight, on a simple ceramic plate, wooden table, "
              "no text, no people, no logos.")
    try:
        r, err = None, None
        for model in IMAGE_FALLBACKS:
            for kw in ({"quality": "low"}, {}):
                try:
                    r = c.images.generate(model=model, prompt=prompt, size="1024x1024", **kw)
                    break
                except Exception as e:
                    err = e
            if r is not None:
                break
        if r is None:
            raise err
        d = r.data[0]
        raw = base64.b64decode(d.b64_json) if getattr(d, "b64_json", None) else None
        if raw is None and getattr(d, "url", None):
            import urllib.request
            raw = urllib.request.urlopen(d.url, timeout=60).read()
        if raw is None:
            return None
        p = os.path.join(IMG_DIR, f"{rid}.jpg")
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.thumbnail((640, 640))
            im.save(p, "JPEG", quality=85)
        except Exception:
            open(p, "wb").write(raw)
        return p
    except Exception as e:
        LAST_ERROR["image"] = f"{type(e).__name__}: {str(e)[:200]}"
        return None


def generate_images(items, workers=4):
    """items: [(rid, name, ingredients)] → 몇 개 만들었는지"""
    todo = [it for it in items if not image_path(it[0])]
    if not todo or not ai_on():
        return 0
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda it: generate_image(*it), todo))
    return sum(r is not None for r in res)


# 사진이 없을 때 쓰는 아이콘
EMOJI = [(r"cake|cupcake|cheesecake", "🍰"), (r"cookie|biscuit", "🍪"), (r"muffin", "🧁"), (r"brownie|chocolate", "🍫"),
         (r"pie|tart", "🥧"), (r"bread|loaf|roll|bun", "🍞"), (r"pancake|waffle", "🥞"), (r"salad", "🥗"),
         (r"soup|stew|chili|chowder", "🍲"), (r"curry", "🍛"), (r"pasta|spaghetti|noodle|lasagna|macaroni", "🍝"),
         (r"pizza", "🍕"), (r"burger", "🍔"), (r"taco|burrito|enchilada|quesadilla", "🌮"), (r"rice", "🍚"),
         (r"shrimp|prawn", "🍤"), (r"fish|salmon|tuna|tilapia|cod", "🐟"), (r"chicken|turkey", "🍗"),
         (r"beef|steak|pork|ham|sausage|meat", "🥩"), (r"egg|omelet|frittata|quiche", "🍳"), (r"smoothie|shake", "🥤"),
         (r"potato", "🥔"), (r"ice cream|sorbet", "🍨")]


def emoji_for(name):
    n = name.lower()
    return next((e for rx, e in EMOJI if re.search(rx, n)), "🍽️")