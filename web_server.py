"""
웹 데모 서버 · 맛핏(MATFIT) — 쇼핑몰처럼 고르는 식이 제약 맞춤 레시피 추천

  python web_server.py            → 데이터 로딩(30초~1분) 후 브라우저가 자동으로 열림 (http://localhost:8000)
  python web_server.py --port 8100 --no-browser

추가 설치 없음 (파이썬 표준 라이브러리 HTTP 서버). 화면은 web/index.html.

먼저 필요한 것 (한 번만):
  python 13_w2v_recommend.py   → out/recipe_vecs.npz
  python 14_taste_change.py    → out/taste_change_risk.csv   (없으면 '바꿔도 맛 괜찮을 확률' 없음)
  python 15_substitute.py      → out/substitute_pairs.csv    (없으면 대체 제안 없음)
AI (선택): .env 에 OPENAI_API_KEY 가 있으면 한글 이름 · 소개 · 단계 번역 · 음식 사진 (ai_helper.py)
"""

import argparse
import ast
import importlib.util
import json
import os
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import ai_helper as AI  # noqa: E402
from ing_canon import canon  # noqa: E402

spec = importlib.util.spec_from_file_location("rec13", os.path.join(HERE, "13_w2v_recommend.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

DIET = {   # 키 · 레시피 열 · 이름 · 단위 · 하루 권장량
    "저염": ("sodium_mg", "sodium_mg", "나트륨", "mg", M.SODIUM_DV_MG),
    "저당": ("sugar_g", "sugar_g", "당류", "g", M.SUGAR_DV_G),
    "다이어트": ("kcal", "calories", "칼로리", "kcal", 2000),
}
LIMIT_ARG = {"sodium_mg": "sodium_max", "sugar_g": "sugar_max", "kcal": "kcal_max"}
CATS = [("전체", None), ("메인", "main-dish"), ("디저트", "desserts"), ("아침", "breakfast"), ("샐러드", "salads"),
        ("수프·스튜", "soups-stews"), ("베이커리", "breads"), ("간식", "snacks"), ("반찬", "side-dishes"),
        ("애피타이저", "appetizers"), ("음료", "beverages")]
CAT_TAG = dict(CATS)
TAG_KO = {t: k for k, t in CATS if t}
PAGE = 24

# 재료 한글 이름 (자주 나오는 것만 · 없으면 영어 그대로)
ING_KO = {
    "chicken": "닭고기", "chicken breast": "닭가슴살", "boneless skinless chicken breasts": "닭가슴살", "chicken breasts": "닭가슴살",
    "chicken thighs": "닭다리살", "ground beef": "다진 소고기", "beef": "소고기", "pork": "돼지고기", "pork chops": "돼지 목살",
    "bacon": "베이컨", "ham": "햄", "sausage": "소시지", "ground turkey": "다진 칠면조", "turkey": "칠면조", "shrimp": "새우",
    "salmon": "연어", "tuna": "참치", "tilapia": "틸라피아", "cod": "대구", "crabmeat": "게살", "scallops": "가리비", "lamb": "양고기",
    "egg": "달걀", "eggs": "달걀", "egg whites": "달걀 흰자", "egg yolks": "달걀 노른자", "milk": "우유", "skim milk": "저지방 우유",
    "buttermilk": "버터밀크", "butter": "버터", "unsalted butter": "무염 버터", "margarine": "마가린", "cream": "크림",
    "heavy cream": "생크림", "whipping cream": "휘핑크림", "sour cream": "사워크림", "cream cheese": "크림치즈", "yogurt": "요거트",
    "plain yogurt": "플레인 요거트", "greek yogurt": "그릭 요거트", "cheese": "치즈", "cheddar cheese": "체다 치즈",
    "sharp cheddar cheese": "체다 치즈", "mozzarella cheese": "모차렐라", "parmesan cheese": "파르메산", "feta cheese": "페타 치즈",
    "ricotta cheese": "리코타", "swiss cheese": "스위스 치즈", "cottage cheese": "코티지 치즈", "monterey jack cheese": "몬터레이 잭",
    "flour": "밀가루", "all-purpose flour": "밀가루", "whole wheat flour": "통밀가루", "bread flour": "강력분", "cornmeal": "옥수수가루",
    "cornstarch": "옥수수 전분", "oats": "귀리", "rolled oats": "오트밀", "quick-cooking oats": "오트밀", "rice": "쌀", "brown rice": "현미",
    "white rice": "흰쌀", "pasta": "파스타", "spaghetti": "스파게티", "penne": "펜네", "macaroni": "마카로니", "egg noodles": "달걀면",
    "noodles": "면", "bread": "빵", "breadcrumbs": "빵가루", "dry breadcrumbs": "빵가루", "panko breadcrumbs": "판코", "tortillas": "토르티야",
    "flour tortillas": "토르티야", "corn tortillas": "옥수수 토르티야", "sugar": "설탕", "white sugar": "설탕", "brown sugar": "황설탕",
    "powdered sugar": "슈가파우더", "honey": "꿀", "maple syrup": "메이플 시럽", "molasses": "당밀", "splenda sugar substitute": "스플렌다",
    "baking powder": "베이킹파우더", "baking soda": "베이킹소다", "yeast": "이스트", "vanilla": "바닐라", "vanilla extract": "바닐라 익스트랙",
    "cocoa": "코코아", "unsweetened cocoa powder": "코코아 파우더", "chocolate chips": "초코칩", "semi-sweet chocolate chips": "초코칩",
    "semisweet chocolate chips": "초코칩", "white chocolate chips": "화이트 초코칩", "cinnamon": "시나몬", "ground cinnamon": "시나몬",
    "nutmeg": "넛맥", "ginger": "생강", "ground ginger": "생강 가루", "fresh ginger": "생강", "cloves": "정향", "allspice": "올스파이스",
    "salt": "소금", "kosher salt": "코셔 소금", "sea salt": "바다 소금", "pepper": "후추", "black pepper": "후추", "fresh ground black pepper": "후추",
    "paprika": "파프리카 가루", "cumin": "커민", "ground cumin": "커민", "chili powder": "칠리 파우더", "cayenne pepper": "카이엔 페퍼",
    "red pepper flakes": "고춧가루", "curry powder": "카레 가루", "turmeric": "강황", "oregano": "오레가노", "dried oregano": "오레가노",
    "basil": "바질", "fresh basil": "바질", "dried basil": "바질", "thyme": "타임", "rosemary": "로즈마리", "parsley": "파슬리",
    "fresh parsley": "파슬리", "cilantro": "고수", "fresh cilantro": "고수", "dill": "딜", "bay leaf": "월계수 잎", "mint": "민트",
    "garlic": "마늘", "garlic cloves": "마늘", "garlic powder": "마늘 가루", "onion": "양파", "onions": "양파", "red onion": "적양파",
    "green onions": "쪽파", "scallions": "쪽파", "shallots": "샬롯", "onion powder": "양파 가루", "carrot": "당근", "carrots": "당근",
    "celery": "셀러리", "potato": "감자", "potatoes": "감자", "sweet potatoes": "고구마", "tomato": "토마토", "tomatoes": "토마토",
    "diced tomatoes": "다진 토마토", "tomato sauce": "토마토소스", "tomato paste": "토마토 페이스트", "cherry tomatoes": "방울토마토",
    "zucchini": "애호박", "mushrooms": "버섯", "spinach": "시금치", "fresh spinach": "시금치", "broccoli": "브로콜리", "cauliflower": "콜리플라워",
    "cabbage": "양배추", "lettuce": "양상추", "cucumber": "오이", "corn": "옥수수", "peas": "완두콩", "frozen peas": "완두콩",
    "green beans": "그린빈", "black beans": "검은콩", "kidney beans": "강낭콩", "chickpeas": "병아리콩", "lentils": "렌틸콩",
    "green bell pepper": "피망", "red bell pepper": "빨간 파프리카", "bell pepper": "파프리카", "jalapeno": "할라피뇨", "avocado": "아보카도",
    "eggplant": "가지", "pumpkin": "호박", "canned pumpkin": "호박 퓌레", "kale": "케일", "asparagus": "아스파라거스",
    "apple": "사과", "apples": "사과", "banana": "바나나", "bananas": "바나나", "ripe bananas": "바나나", "blueberries": "블루베리",
    "strawberries": "딸기", "raspberries": "라즈베리", "cranberries": "크랜베리", "dried cranberries": "건크랜베리", "raisins": "건포도",
    "lemon": "레몬", "lemon juice": "레몬즙", "fresh lemon juice": "레몬즙", "lemon zest": "레몬 제스트", "lime": "라임", "lime juice": "라임즙",
    "orange": "오렌지", "orange juice": "오렌지주스", "pineapple": "파인애플", "peaches": "복숭아", "mango": "망고", "coconut": "코코넛",
    "flaked coconut": "코코넛 플레이크", "dates": "대추야자", "applesauce": "사과소스", "unsweetened applesauce": "사과소스",
    "walnuts": "호두", "pecans": "피칸", "almonds": "아몬드", "sliced almonds": "아몬드 슬라이스", "peanuts": "땅콩", "peanut butter": "땅콩버터",
    "creamy peanut butter": "땅콩버터", "cashews": "캐슈너트", "pine nuts": "잣", "sesame seeds": "참깨", "olive oil": "올리브유",
    "extra virgin olive oil": "올리브유", "vegetable oil": "식용유", "canola oil": "카놀라유", "sesame oil": "참기름", "coconut oil": "코코넛 오일",
    "oil": "기름", "soy sauce": "간장", "low sodium soy sauce": "저염 간장", "worcestershire sauce": "우스터소스", "dijon mustard": "디종 머스터드",
    "mustard": "머스터드", "ketchup": "케첩", "mayonnaise": "마요네즈", "salsa": "살사", "hot sauce": "핫소스", "balsamic vinegar": "발사믹 식초",
    "vinegar": "식초", "apple cider vinegar": "사과 식초", "red wine vinegar": "레드와인 식초", "white wine": "화이트와인", "red wine": "레드와인",
    "chicken broth": "닭 육수", "chicken stock": "닭 육수", "beef broth": "소고기 육수", "vegetable broth": "채소 육수", "water": "물",
    "tofu": "두부", "coconut milk": "코코넛 밀크", "almond milk": "아몬드 밀크", "graham cracker crumbs": "그레이엄 크래커",
    "cake mix": "케이크 믹스", "yellow cake mix": "케이크 믹스", "chocolate cake mix": "초코 케이크 믹스", "pie crust": "파이 크러스트",
    "frozen whipped topping": "휘핑 토핑", "cool whip": "휘핑 토핑", "sweetened condensed milk": "연유", "evaporated milk": "무가당 연유",
    # 과일
    "kiwi": "키위", "kiwi fruit": "키위", "watermelon": "수박", "cantaloupe": "멜론", "melon": "멜론", "grapes": "포도",
    "pear": "배", "pears": "배", "plums": "자두", "cherries": "체리", "apricots": "살구", "figs": "무화과", "papaya": "파파야",
    "grapefruit": "자몽", "tangerine": "귤", "mandarin oranges": "귤", "persimmon": "감", "pomegranate": "석류",
    "blackberries": "블랙베리", "rhubarb": "루바브", "prunes": "자두말랭이",
    # 채소 · 버섯
    "radish": "무", "daikon": "무", "beets": "비트", "leek": "대파", "leeks": "대파", "bean sprouts": "숙주",
    "bok choy": "청경채", "napa cabbage": "배추", "chinese cabbage": "배추", "sweet potato": "고구마", "yam": "마",
    "okra": "오크라", "artichoke hearts": "아티초크", "brussels sprouts": "방울양배추", "arugula": "루콜라", "parsnips": "파스닙",
    "turnip": "순무", "shiitake mushrooms": "표고버섯", "portabella mushrooms": "포토벨로 버섯", "button mushrooms": "양송이버섯",
    "mushroom": "버섯", "seaweed": "김", "nori": "김", "kimchi": "김치", "olives": "올리브", "black olives": "올리브", "capers": "케이퍼",
    "pickles": "피클", "sauerkraut": "사워크라우트", "chives": "부추", "green chilies": "풋고추", "chipotle": "치폴레",
    # 고기 · 해산물 · 기타
    "duck": "오리고기", "veal": "송아지고기", "anchovies": "멸치", "sardines": "정어리", "mussels": "홍합", "clams": "조개",
    "oysters": "굴", "squid": "오징어", "octopus": "문어", "lobster": "랍스터", "crab": "게", "pepperoni": "페퍼로니",
    "prosciutto": "프로슈토", "chorizo": "초리조", "hot dogs": "핫도그 소시지",
    # 견과 · 씨앗 · 곡물
    "hazelnuts": "헤이즐넛", "pistachios": "피스타치오", "macadamia nuts": "마카다미아", "sunflower seeds": "해바라기씨",
    "pumpkin seeds": "호박씨", "flax seed": "아마씨", "chia seeds": "치아씨드", "quinoa": "퀴노아", "barley": "보리",
    "couscous": "쿠스쿠스", "bulgur": "불구르", "buckwheat": "메밀",
    # 유제품 · 양념 · 기타
    "goat cheese": "염소 치즈", "blue cheese": "블루치즈", "gouda": "고다 치즈", "brie": "브리 치즈", "ghee": "기", "lard": "라드",
    "shortening": "쇼트닝", "gelatin": "젤라틴", "mustard seeds": "겨자씨", "wasabi": "와사비", "horseradish": "홍고추냉이",
    "fish sauce": "피시소스", "oyster sauce": "굴소스", "hoisin sauce": "호이신 소스", "miso": "된장", "tahini": "타히니",
    "beer": "맥주", "rum": "럼", "brandy": "브랜디", "bourbon": "버번", "coffee": "커피", "instant coffee": "인스턴트 커피",
    "green tea": "녹차", "splenda": "스플렌다(감미료)", "splenda granular": "스플렌다(감미료)", "stevia": "스테비아(감미료)",
    "truvia": "트루비아(감미료)", "sugar substitute": "설탕 대체 감미료", "agave nectar": "아가베 시럽", "fat-free sour cream": "무지방 사워크림",
    "low-fat sour cream": "저지방 사워크림", "light sour cream": "라이트 사워크림", "fat free yogurt": "무지방 요거트", "egg beaters": "달걀 대체품", "marshmallows": "마시멜로", "caramel": "캐러멜", "nutella": "누텔라", "msg": "MSG", "alcohol": "술",
}
CAT_NOUN = {"메인": "메인 요리", "디저트": "디저트", "아침": "아침 메뉴", "샐러드": "샐러드", "수프·스튜": "수프", "베이커리": "베이커리",
            "간식": "간식", "반찬": "곁들임 요리", "애피타이저": "애피타이저", "음료": "음료", "레시피": "요리"}
STAPLE = {"salt", "pepper", "black pepper", "water", "oil", "sugar", "flour", "all-purpose flour", "butter", "eggs", "egg", "milk",
          "garlic", "onion", "baking soda", "baking powder", "vanilla", "vanilla extract", "olive oil", "vegetable oil",
          "fresh ground black pepper", "salt and pepper", "kosher salt", "garlic cloves", "unsalted butter", "white sugar"}
S = {}   # 불러온 데이터


# ── 로딩 ───────────────────────────────────────────────────
def load():
    t0 = time.time()
    if not os.path.exists("out/recipe_vecs.npz"):
        sys.exit("out/recipe_vecs.npz 가 없습니다. 먼저 python 13_w2v_recommend.py 를 한 번 돌려 주세요.")
    M.USE_SMOOTHED[0] = False   # 비슷한 레시피에서 빌려 온 맛 값은 쓰지 않음 (그 레시피의 실제 리뷰만)
    rec, rv = M.load(None)
    z = np.load("out/recipe_vecs.npz")
    rec = rec.set_index("id").loc[z["ids"]].reset_index()
    rec = M.recipe_stats(rec, rv)
    R = M.Recommender(rec, z["ingr"], z["item"], z["has_item"], 0.5)
    print("[웹] 레시피 상세 정보 읽는 중…", flush=True)
    info = pd.read_csv("data/RAW_recipes.csv",
                       usecols=["id", "minutes", "n_steps", "steps", "description", "ingredients"]).set_index("id")
    info = info.reindex(rec["id"])
    minutes = info["minutes"].fillna(0).clip(0, 24 * 60).to_numpy()
    risk = pd.read_csv("out/taste_change_risk.csv") if os.path.exists("out/taste_change_risk.csv") else None
    # 재료별 효과 (23_taste_shap.py 의 SHAP 결과): 그 재료가 있으면 과함(+) / 부족(−) 쪽으로 얼마나 미나
    ing_eff = {}
    for f in sorted(os.listdir("out")) if os.path.isdir("out") else []:
        if f.startswith("taste_shap_ing_") and f.endswith(".csv"):
            t = pd.read_csv(os.path.join("out", f))
            if {"바꾼 것", "영어", "순효과(과함−부족)"} <= set(t.columns):
                for _, r in t.iterrows():
                    ing_eff.setdefault(r["바꾼 것"], {})[str(r["영어"])] = float(r["순효과(과함−부족)"])
    subs = None
    if os.path.exists("out/substitute_pairs.csv"):
        sp = pd.read_csv("out/substitute_pairs.csv")
        subs = sp[(sp["사례수"] >= 5) & (sp["성공률"] >= 0.8)].sort_values("신뢰하한", ascending=False)
    cat = []
    for tags in rec["tags"]:
        cat.append(next((ko for ko, t in CATS[1:] if f"'{t}'" in tags), "레시피"))
    hist = rv[["user_id", "recipe_id", "rating", "date"]]
    from collections import Counter
    df_ing = Counter(t for L in rec["ing_list"] for t in set(L))
    # 맛 리뷰 개수 (빌려 온 값 없이 실제 리뷰만): 레시피 × 맛 → [부족, 딱 좋음, 과함]
    ids = rec["id"].to_numpy()
    counts, thr = {}, {}
    for ax in M.TASTE_AXES:
        if ax not in rv.columns:
            continue
        v = rv[["recipe_id", ax]].dropna()
        cols = [(v[ax] < 0), (v[ax] == 0), (v[ax] > 0)]
        arr = np.vstack([c.groupby(v["recipe_id"]).sum().reindex(ids).fillna(0).to_numpy() for c in cols]).T.astype(int)
        counts[ax] = arr
        n = arr.sum(1)
        ok = n >= 3
        share = arr[ok] / n[ok, None]
        # '눈에 띈다' = 그 맛 리뷰가 3개 이상인 레시피 중 상위 25% (맛마다 기준이 달라서)
        thr[ax] = [float(np.percentile(share[:, j], 75)) if ok.sum() else 1.0 for j in range(3)]
    print("[웹] 맛 리뷰 문장 읽는 중…", flush=True)
    quotes = load_quotes(set(ids))
    S.update(R=R, rec=rec, info=info, minutes=minutes, risk=risk, ing_eff=ing_eff, subs=subs, cat=np.array(cat),
             hist=hist, df_ing=df_ing, counts=counts, thr=thr, quotes=quotes, n_steps=info["n_steps"].fillna(0).to_numpy(), names=rec["name"].to_numpy(), ids=rec["id"].to_numpy())
    print(f"[웹] 준비 완료 ({time.time() - t0:.0f}초)", flush=True)


def load_quotes(keep_ids):
    """맛 표현이 있는 리뷰 문장만 (상세 페이지에 실제 리뷰로 보여줌)."""
    path = M.LABELS_PATH
    if not os.path.exists(path):
        return pd.DataFrame(columns=["recipe_id", "review"] + list(M.TASTE_AXES))
    axes = list(M.TASTE_AXES)
    parts = []
    for ch in pd.read_csv(path, usecols=lambda c: c in ["recipe_id", "review"] + axes, chunksize=200_000):
        have = [a for a in axes if a in ch.columns]
        ch = ch[ch[have].notna().any(axis=1) & ch["recipe_id"].isin(keep_ids)]
        ch["review"] = ch["review"].astype(str).str.slice(0, 600)
        parts.append(ch)
    q = pd.concat(parts) if parts else pd.DataFrame()
    return q.sort_values("recipe_id").set_index("recipe_id")


OK_WORD = {"salty": "간이 딱 좋다", "sweet": "단맛이 딱 좋다", "rich": "풍미가 딱 좋다", "dryness": "촉촉함이 딱 좋다"}


def taste_signal(i):
    """카드에 보여줄 맛 신호: 눈에 띄는 불만 하나 · 눈에 띄는 칭찬 하나 (실제 리뷰 개수로)."""
    warn, good, total = None, None, 0
    for ax, (ko, lo_w, hi_w) in M.TASTE_AXES.items():
        if ax not in S["counts"]:
            continue
        lo, ok, hi = S["counts"][ax][i]
        n = lo + ok + hi
        total = max(total, n)
        if n < 3:
            continue
        t = S["thr"][ax]
        for k, word, j in ((lo, lo_w, 0), (hi, hi_w, 2)):
            if k >= 3 and k / n >= max(t[j], 0.25) and (warn is None or k / n > warn["share"]):
                warn = {"word": word, "k": int(k), "n": int(n), "share": round(k / n, 2), "axis": ko}
        if ok >= 3 and ok / n >= max(t[1], 0.3) and (good is None or ok / n > good["share"]):
            good = {"word": OK_WORD[ax], "k": int(ok), "n": int(n), "share": round(ok / n, 2), "axis": ko}
    return {"warn": warn, "good": good, "n": int(total)}


def pick_sentence(text, ax):
    import config as C
    sents = re.split(r"(?<=[.!?])\s+", str(text))
    rx = C.MENTION.get(ax)
    hit = next((x for x in sents if rx is not None and rx.search(x)), sents[0] if sents else "")
    return hit.strip()[:160]


# ── 공통 ───────────────────────────────────────────────────
def title(s):
    s = re.sub(r"\s+", " ", str(s)).strip()
    return " ".join(w if w in {"and", "with", "of", "in", "a", "the", "or"} else w[:1].upper() + w[1:] for w in s.split(" "))


def ko_names(rids):
    names = AI._load("names")
    return {int(r): names.get(str(int(r)), {}) for r in rids}


def img_url(rid):
    return f"/img/{rid}.jpg" if AI.image_path(rid) else None


def axes_of(diets):
    return None   # 식단 → 맛 연결은 근거가 없어 쓰지 않음 (맛은 네 가지 모두 실제 리뷰 개수로)


def good_sort_score(cand):
    """'맛 리뷰 좋은 순': 그 레시피에 실제로 달린 '딱 좋다' 리뷰 수 (네 맛 합).
    맛 언급 3개 미만은 뒤로 · 동점이면 '딱 좋다' 비율 → 리뷰 수 순."""
    ok = np.zeros(len(cand)); n = np.zeros(len(cand))
    for ax, arr in S["counts"].items():
        ok += arr[cand, 1]; n += arr[cand].sum(1)
    share = np.where(n > 0, ok / np.maximum(n, 1), 0)
    return np.lexsort((S["R"].pop[cand], share, ok, n >= 3))   # 마지막 키가 1순위, 오름차순


def sub_for(i, diets, avoid):
    subs = S["subs"]
    if subs is None:
        return []
    have = {t.replace("_", " ") for t in S["rec"]["ing_list"].iat[i]}
    out = []
    keys = [DIET[d][0] for d in diets] or ["sugar_g", "kcal", "sodium_mg"]
    for dk in keys:
        for it in M.DIET_SUB_ITEMS[dk]:
            if it in have and not any(o["from"] == it for o in out):
                c = subs[subs["sub_from"] == it]
                if avoid:
                    c = c[[not any(re.search(M.ALLERGENS.get(M.ALLERGEN_ALIAS.get(a, a), rf"\b{re.escape(a)}"), t, re.I)
                                   for a in avoid) for t in c["sub_to"]]]
                if len(c):
                    r0 = c.iloc[0]
                    out.append({"from": it, "to": r0["sub_to"], "p": round(float(r0["성공률"]), 2), "n": int(r0["사례수"]),
                                "why": {"sodium_mg": "저염", "sugar_g": "저당", "kcal": "다이어트"}[dk],
                                "from_ko": to_ko(it), "to_ko": to_ko(r0["sub_to"]), "gain": gain_of(r0["sub_to"])})
    return out[:3]


ING_TH = 0.01      # 재료 효과가 이보다 작으면 근거로 쓰지 않음 (랜덤 포레스트 SHAP, 확률 단위)


def josa(word, a, b):
    """받침이 있으면 a, 없으면 b (이/가, 을/를)."""
    ch = word.strip()[-1:] if word.strip() else ""
    if "가" <= ch <= "힣":
        return a if (ord(ch) - 0xAC00) % 28 else b
    return b


def ing_reason(rid, mod, lo_w, hi_w, p_low, p_high):
    """이 레시피에 든 재료 중, SHAP 으로 본 효과가 큰 재료로 한 줄 근거."""
    eff = S.get("ing_eff", {}).get(mod)
    if not eff:
        return None
    i = int(S["R"].idx[rid])
    have = {canon(t) for t in S["rec"]["ing_list"].iat[i]}
    hits = sorted(((e, v) for e, v in eff.items() if e in have), key=lambda t: -t[1])
    hi = [e for e, v in hits if v >= ING_TH][:2]
    lo = [e for e, v in hits[::-1] if v <= -ING_TH][:2]
    for side in (["hi", "lo"] if p_high >= p_low else ["lo", "hi"]):
        L, w = (hi, hi_w) if side == "hi" else (lo, lo_w)
        if L:
            names = "·".join(to_ko(e) for e in L)
            return f"{names}{josa(names, '이', '가')} 들어 있어 ‘{w}’ 쪽으로 기울기 쉬운 레시피예요."
    return None


def change_for(rid, diets):
    rk = S["risk"]
    if rk is None:
        return []
    out = []
    for d in diets:
        mod = M.DIET_MOD[DIET[d][0]]
        r = rk[(rk["바꾼 것"] == mod) & (rk["recipe_id"] == rid)]
        ax = M.DIET_AXES[DIET[d][0]][-1]
        ko, lo_w, hi_w = M.TASTE_AXES[ax]
        if len(r):
            r = r.iloc[0]
            pl, po, ph = float(r["p_부족"]), float(r["p_적당"]), float(r["p_과함"])
            out.append({"mod": mod, "axis": ko, "lo": lo_w, "hi": hi_w, "p_low": pl, "p_ok": po, "p_high": ph,
                        "why": ing_reason(rid, mod, lo_w, hi_w, pl, ph)})
        else:
            out.append({"mod": mod, "axis": ko, "lo": lo_w, "hi": hi_w, "p_ok": None})
    return out


KO_ING = {}
for _en, _ko in ING_KO.items():
    KO_ING.setdefault(_ko, set()).add(_en)


def to_en(word):
    """직접 입력한 피할 재료 → 영어 재료 이름들 (한글이면 사전으로, 영어면 그대로)."""
    w = word.strip().lower()
    if not w:
        return []
    if re.search(r"[가-힣]", w):
        w = w.replace(" ", "")
        norm = {ko.replace(" ", ""): ens for ko, ens in KO_ING.items()}
        if w in norm:                                   # 정확히 같은 이름 (김치 → kimchi, 배 → pear)
            return sorted(norm[w])
        hits = set()
        if len(w) >= 2:
            for ko, ens in norm.items():
                if w in ko or (len(ko) >= 2 and ko in w):   # 버섯 → 표고버섯 · 양송이버섯 …
                    hits |= ens
        return sorted(hits)          # 사전에 없으면 빈 목록 → 화면에서 "영어로 입력" 안내
    return [w]


def to_ko(en):
    e = str(en).strip().lower()
    return ING_KO.get(e) or ING_KO.get(e.rstrip("s")) or ING_KO.get(e + "s") or ING_KO.get(e + "es") or e


# 바꾸면 실제로 무엇이 줄어드는지 (대체 재료 이름으로 판단 · 모르면 표시 안 함)
GAIN = [
    (r"splenda|stevia|truvia|sugar[ -]?(?:free|substitute)|sweetener|erythritol|monk fruit|xylitol|unsweetened", "당 ↓"),
    (r"low[ -]?sodium|reduced[ -]?sodium|unsalted|no[ -]salt|salt[ -]?free|mrs\.? dash", "나트륨 ↓"),
    (r"applesauce|greek yogurt|yogurt|egg whites?|egg beaters|skim|fat[ -]?free|non[ -]?fat|low[ -]?fat|reduced[ -]?fat|light |lite |"
     r"cooking spray|mashed banana|pumpkin|cottage cheese|ground turkey|turkey bacon", "지방·칼로리 ↓"),
]


def gain_of(to):
    t = " " + str(to).lower() + " "
    return next((g for rx, g in GAIN if re.search(rx, t)), None)


def josa(word, a, b):
    """받침 있으면 a, 없으면 b (한글 끝글자 기준, 영어면 b)."""
    ch = word[-1] if word else ""
    if "가" <= ch <= "힣":
        return a if (ord(ch) - 0xAC00) % 28 else b
    return b


def key_ings(i, k=3):
    """그 레시피다운 재료: 흔한 기본 재료는 빼고, 덜 흔한(특징적인) 재료 순."""
    L = [t.replace("_", " ") for t in S["rec"]["ing_list"].iat[i]]
    cand = [t for t in L if t not in STAPLE] or L
    cand = sorted(dict.fromkeys(cand), key=lambda t: (t not in ING_KO, S["df_ing"].get(t.replace(" ", "_"), 0) < 30,
                                                      S["df_ing"].get(t.replace(" ", "_"), 0)))
    return [ING_KO.get(t, t) for t in cand[:k]]


def summary(i, axes):
    """API 없이 데이터만으로 만드는 한글 요약 2~3줄."""
    rec = S["rec"]
    ks = key_ings(i)
    cat = CAT_NOUN.get(S["cat"][i], "요리")
    lines = []
    if ks:
        joined = "·".join(ks)
        lines.append(f"{joined}{josa(ks[-1], '으로', '로')} 만드는 {cat}예요.")
    m, n_ing, n_st = int(S["minutes"][i]), len(rec["ing_list"].iat[i]), int(S["n_steps"][i])
    easy = " · 간단해요" if m and m <= 30 and n_st and n_st <= 6 else ""
    lines.append(f"{m}분 · 재료 {n_ing}가지" + (f" · {n_st}단계" if n_st else "") + easy)
    d = S["info"]["description"].iat[i]
    desc = "" if pd.isna(d) else re.split(r"(?<=[.!?])\s", str(d).strip())[0][:110]
    return {"keys": ks, "lines": lines, "desc": desc}


def card(i, diets, axes, because=None, base_val=None, why=None, have=None):
    rec = S["rec"]
    rid = int(S["ids"][i])
    nut = {"kcal": float(rec["calories"].iat[i]), "sodium": float(rec["sodium_mg"].iat[i]),
           "sugar": float(rec["sugar_g"].iat[i])}
    main = []
    for d in diets:      # 고른 식이 제약마다 하나씩 (여러 개 고르면 여러 줄)
        key, col, nm, unit, dv = DIET[d]
        v = float(rec[col].iat[i])
        cut = None
        if base_val and base_val.get(d):
            cut = round((base_val[d] - v) / base_val[d] * 100) if base_val[d] > 0 else None
        main.append({"label": nm, "value": round(v), "unit": unit, "cut": cut, "diet": d})
    return {"id": rid, "name": title(S["names"][i]), "cat": S["cat"][i], "minutes": int(S["minutes"][i]),
            "rating": round(float(rec["rating_bayes"].iat[i]), 2), "reviews": int(rec["n_reviews"].iat[i]),
            "signal": taste_signal(i), "nut": nut, "main": main,
            "because": title(because) if because else None, "why": why, "have": have, "img": img_url(rid), "emoji": AI.emoji_for(S["names"][i]),
            "sub": (sub_for(i, diets, [])[:1] or [None])[0] if diets else None, **summary(i, axes)}


def has_ing(rows_idx, en):
    t = S["rec"]["ing_text"].to_numpy()[rows_idx]
    rx = re.compile(rf"\b{re.escape(en)}", re.I)
    return np.array([bool(rx.search(str(x))) for x in t])


def have_count(cand, have):
    """가진 재료 중 몇 가지가 들어가는지 (한 단어가 여러 영어 이름이면 그중 하나만 있어도 1)."""
    n = np.zeros(len(cand), int)
    for _, ens in have:
        m = np.zeros(len(cand), bool)
        for en in ens:
            m |= has_ing(cand, en)
        n += m
    return n


def have_names(i, have):
    got = [wd for wd, ens in have if any(has_ing(np.array([i]), en)[0] for en in ens)]
    return {"got": got, "n": len(have)}


def why_lines(page_ids, cand, rows, w, sort, like_of, diets):
    """카드마다 '왜 추천됐나' 한 줄: 순위 점수에서 취향 쪽과 인기 쪽 중 어느 쪽 몫이 컸는지로 고른다."""
    R, rec = S["R"], S["rec"]
    out = {}
    pos_of = {int(c): k for k, c in enumerate(cand)}
    if sort == "rec":
        lp = M.zscore(np.log1p(R.pop[cand].astype(float)))
        pop_part = M.FINAL_CFG["lam"] * lp
        taste_part = R.final_score(rows, w, cand) - pop_part if len(rows) else np.zeros(len(cand))
    mine = set(int(r) for r in rows) if len(rows) else set()
    for i in page_ids:
        i = int(i)
        n_rev = int(rec["n_reviews"].iat[i])
        if i in mine:
            out[i] = ("mine", "♥ 내가 찜한 레시피예요")
            continue
        if sort == "rec":
            k = pos_of[i]
            t, p = float(taste_part[k]), float(pop_part[k])
            if len(rows) and i in like_of and t > 0.5:      # 취향 점수가 후보 평균보다 0.5 표준편차 이상 높을 때
                j = like_of[i]
                common = [ING_KO.get(x.replace("_", " "), x.replace("_", " ")) for x in rec["ing_list"].iat[i]
                          if x in set(rec["ing_list"].iat[j]) and x.replace("_", " ") not in STAPLE][:2]
                tail = f" ({'·'.join(common)} 공통)" if common else ""
                out[i] = ("taste", f"내가 좋아한 ‘{title(S['names'][j])}’ 레시피와 재료가 비슷해요{tail}")
            elif len(rows) and t > 0:
                out[i] = ("both", f"리뷰 {n_rev:,}개로 검증됐고, 내 취향과도 가까워요")
            else:
                out[i] = ("pop", f"별점 {float(rec['rating_bayes'].iat[i]):.1f} · 리뷰 {n_rev:,}개, 많이 검증된 레시피예요")
        elif sort == "pop":
            out[i] = ("pop", f"리뷰가 많은 순 · 리뷰 {n_rev:,}개")
        elif sort == "quick":
            out[i] = ("quick", f"{int(S['minutes'][i])}분이면 만들 수 있어요")
        elif sort == "light" and diets:
            key, col, nm, unit, dv = DIET[diets[0]]
            out[i] = ("light", f"{nm}이 낮은 순 · {float(rec[col].iat[i]):,.0f}{unit}")
    return out


# ── 추천 ───────────────────────────────────────────────────
def recommend(q):
    R, rec = S["R"], S["rec"]
    diets = [d for d in q.get("diets", []) if d in DIET]
    allergens = [a for a in q.get("allergens", []) if a in M.ALLERGENS]
    avoid = allergens + [e for a in q.get("avoid", []) for e in to_en(str(a))]
    unknown = [a for a in q.get("avoid", []) if not to_en(str(a))]
    tag = CAT_TAG.get(q.get("cat", "전체"))
    query = (q.get("q") or "").strip().lower() or None
    limits = {DIET[d][0]: float(q.get("limits", {}).get(d) or M.MEAL_DEFAULT[DIET[d][0]]) for d in diets}
    raw_h = [h for h in q.get("history", []) if int(h[0]) in R.idx.index]
    hist = [(int(h[0]), int(h[1])) for h in raw_h]
    # 이미 요리한 레시피만 다시 추천하지 않음 (찜은 취향에만 반영하고 목록에는 남김)
    cooked = np.array(sorted({int(R.idx[int(h[0])]) for h in raw_h if (h[2] if len(h) > 2 else "cook") != "like"}), dtype=int)
    M.FINAL_CFG["lam"] = 0.25 if q.get("mode") == "taste" else M.FINAL_LAMBDA
    max_min = q.get("max_min")
    have_words = [str(a).strip() for a in q.get("have", []) if str(a).strip()]
    have = [(wd, to_en(wd)) for wd in have_words]
    have = [(wd, ens) for wd, ens in have if ens]
    unknown += [wd for wd in have_words if not to_en(wd)]
    sort = q.get("sort", "rec")
    page = int(q.get("page", 0))
    axes = axes_of(diets)

    filt = dict(query=query, tag=tag, avoid=avoid, **{LIMIT_ARG[k]: v for k, v in limits.items()})
    rows, w = R.rows(hist)

    def cands(f):
        c = R.candidates(exclude=cooked, **f)
        c = c[R.pop[c] >= 3]
        if max_min:
            c = c[(S["minutes"][c] > 0) & (S["minutes"][c] <= float(max_min))]
        if have:        # 가진 재료가 하나라도 들어간 레시피만
            c = c[have_count(c, have) > 0]
        return c

    cand = cands(filt)
    # 기대효과 기준: 같은 메뉴 · 같은 알레르기 · 식이 제약 없이 인기순
    bfilt = {**filt, "sodium_max": None, "sugar_max": None, "kcal_max": None}
    bc = cands(bfilt)
    base_top = bc[np.argsort(-R.pop[bc])[:12]] if len(bc) else bc
    base_val = {d: float(rec[DIET[d][1]].to_numpy()[base_top].mean()) for d in diets} if len(base_top) else {}

    if len(cand) == 0:
        return {"total": 0, "items": [], "effect": None, "page": page, "unknown": unknown}

    if sort == "pop":
        score = R.pop[cand].astype(float)
    elif sort == "taste":
        score = np.empty(len(cand)); score[good_sort_score(cand)] = np.arange(len(cand))
    elif sort == "light":
        col = DIET[diets[0]][1] if diets else "calories"
        score = -rec[col].to_numpy()[cand]
    elif sort == "quick":
        score = -S["minutes"][cand] + 1e-6 * R.pop[cand]
    else:
        score = R.final_score(rows, w, cand)
    hc = have_count(cand, have) if have else np.zeros(len(cand))
    order = cand[np.lexsort((-score, -hc))]      # 가진 재료를 많이 쓰는 순 → 그 안에서 원래 점수 순
    top_rec = order[:12]
    page_ids = order[page * PAGE:(page + 1) * PAGE]

    because, like_of = {}, {}
    if len(rows) and len(page_ids):
        pos = rows[w > 0] if (w > 0).any() else rows
        sims = R.ingr[page_ids] @ R.ingr[pos].T
        sims[page_ids[:, None] == pos[None, :]] = -np.inf      # 자기 자신(찜한 레시피)과는 비교하지 않음
        best = sims.argmax(1)
        for k, (i, j) in enumerate(zip(page_ids, best)):
            if np.isfinite(sims[k, j]):
                because[int(i)] = S["names"][pos[j]]
                like_of[int(i)] = int(pos[j])
    why = why_lines(page_ids, cand, rows, w, sort, like_of, diets) if len(page_ids) else {}
    have_of = {int(i): have_names(int(i), have) for i in page_ids} if have else {}

    effect = None
    if diets and len(base_top):
        rows_e = []
        for d in diets:
            key, col, nm, unit, dv = DIET[d]
            b = base_val[d]
            r_ = float(rec[col].to_numpy()[top_rec].mean())
            rows_e.append({"diet": d, "label": nm, "unit": unit, "base": round(b), "rec": round(r_),
                           "cut": round((b - r_) / b * 100) if b > 0 else 0, "dv_base": round(b / dv * 100),
                           "dv_rec": round(r_ / dv * 100), "day": round((b - r_) * 3), "limit": limits[key]})
        sb = [taste_signal(int(i)) for i in base_top]
        sr = [taste_signal(int(i)) for i in top_rec]
        effect = {"rows": rows_e,
                  "warn_base": sum(x["warn"] is not None for x in sb), "warn_rec": sum(x["warn"] is not None for x in sr),
                  "good_base": sum(x["good"] is not None for x in sb), "good_rec": sum(x["good"] is not None for x in sr),
                  "n_base": len(sb), "n_rec": len(sr),
                  "rating_base": round(float(rec["rating_bayes"].to_numpy()[base_top].mean()), 2),
                  "rating_rec": round(float(rec["rating_bayes"].to_numpy()[top_rec].mean()), 2)}

    items = [card(int(i), diets, axes, because.get(int(i)) if why.get(int(i), ("", ""))[0] == "taste" else None, base_val,
                  why.get(int(i), (None, None))[1], have_of.get(int(i))) for i in page_ids]
    kn = ko_names([it["id"] for it in items])
    for it in items:
        it["ko"] = kn[it["id"]].get("ko_name")
        it["summary"] = kn[it["id"]].get("summary")
    return {"total": int(len(cand)), "items": items, "effect": effect, "page": page, "have": [wd for wd, _ in have],
            "has_more": (page + 1) * PAGE < len(cand), "personal": bool(len(rows)), "unknown": unknown}


def detail(rid, q):
    R, rec, info = S["R"], S["rec"], S["info"]
    if rid not in R.idx.index:
        return {"error": "없는 레시피"}
    i = int(R.idx[rid])
    diets = [d for d in q.get("diets", [""])[0].split(",") if d in DIET]
    avoid = [a for a in q.get("allergens", [""])[0].split(",") if a]
    custom = [e for a in q.get("avoid", [""])[0].split(",") if a for e in to_en(a)]
    axes = axes_of(diets)
    try:
        ings = ast.literal_eval(info["ingredients"].iat[i])
    except Exception:
        ings = []
    try:
        steps = ast.literal_eval(info["steps"].iat[i])
    except Exception:
        steps = []
    flags = []
    for g in ings:
        hit = [a for a in M.ALLERGENS if re.search(M.ALLERGENS[a], g, re.I)]
        mine = [c for c in custom if re.search(rf"\b{re.escape(c)}", g, re.I)]
        flags.append({"name": g, "allergens": hit + ["직접 입력"] * bool(mine),
                      "avoid": any(a in avoid for a in hit) or bool(mine)})
    taste = []
    Q = S["quotes"]
    qr = Q.loc[[rid]] if rid in Q.index else Q.iloc[0:0]
    for ax, (ko, lo_w, hi_w) in M.TASTE_AXES.items():
        if ax not in S["counts"]:
            continue
        lo, ok, hi = (int(x) for x in S["counts"][ax][i])
        if lo + ok + hi == 0:
            continue
        qs = {}
        if ax in qr.columns:
            for side, m in (("lo", qr[ax] < 0), ("ok", qr[ax] == 0), ("hi", qr[ax] > 0)):
                sents = [pick_sentence(t, ax) for t in qr.loc[m.fillna(False).to_numpy(), "review"].head(8)]
                qs[side] = list(dict.fromkeys(x for x in sents if x))[:2]      # 같은 문장 반복 제거
        taste.append({"axis": ko, "lo_w": lo_w, "ok_w": OK_WORD[ax], "hi_w": hi_w, "lo": lo, "ok": ok, "hi": hi, "quotes": qs})
    taste.sort(key=lambda t: -(t["lo"] + t["ok"] + t["hi"]))
    desc = info["description"].iat[i]
    sim = R.similar(rid, k=30)
    sim = sim[sim["n_reviews"] >= 3].head(8)
    sim_cards = [card(int(R.idx[s]), diets, axes) for s in sim["id"]]
    kn = ko_names([rid] + [c["id"] for c in sim_cards])
    for c in sim_cards:
        c["ko"] = kn[c["id"]].get("ko_name")
    nutr = {"kcal": round(float(rec["calories"].iat[i])), "sodium": round(float(rec["sodium_mg"].iat[i])),
            "sugar": round(float(rec["sugar_g"].iat[i]), 1)}
    for c in ("fat_pdv", "protein_pdv", "satfat_pdv", "carbs_pdv"):
        if c in rec.columns and pd.notna(rec[c].iat[i]):
            nutr[c] = round(float(rec[c].iat[i]))
    sm = summary(i, axes)
    return {"id": rid, "name": title(S["names"][i]), "ko": kn[rid].get("ko_name"), "summary": kn[rid].get("summary"),
            "keys": sm["keys"], "lines": sm["lines"],
            "cat": S["cat"][i], "minutes": int(S["minutes"][i]), "rating": round(float(rec["rating_bayes"].iat[i]), 2),
            "reviews": int(rec["n_reviews"].iat[i]), "img": img_url(rid), "emoji": AI.emoji_for(S["names"][i]),
            "description": "" if pd.isna(desc) else str(desc), "ingredients": flags, "steps": steps,
            "steps_ko": AI._load("steps").get(str(rid)), "nutr": nutr, "taste": taste,
            "change": change_for(rid, diets), "subs": sub_for(i, diets, avoid + custom), "similar": sim_cards,
            "url": f"https://www.food.com/recipe/{re.sub(r'[^a-z0-9]+', '-', S['names'][i].lower()).strip('-')}-{rid}",
            "limits": {d: M.MEAL_DEFAULT[DIET[d][0]] for d in diets}}


def ai_fill(ids):
    """한글 이름 · 소개 (AI 켜져 있을 때만). 화면이 먼저 뜨고 나중에 채워진다."""
    R, info = S["R"], S["info"]
    items = []
    for rid in ids[:24]:
        if rid not in R.idx.index:
            continue
        i = int(R.idx[rid])
        try:
            ings = ast.literal_eval(info["ingredients"].iat[i])
        except Exception:
            ings = []
        d = info["description"].iat[i]
        items.append({"id": rid, "name": S["names"][i], "description": "" if pd.isna(d) else str(d)[:300],
                      "ingredients": ings, "minutes": int(S["minutes"][i]), "facts": []})
    out = AI.describe(items, context_key="card")
    return {str(k): {"ko": v.get("ko_name"), "summary": v.get("summary")} for k, v in out.items()}


def ai_images(ids):
    R, info = S["R"], S["info"]
    todo = []
    for rid in ids[:12]:
        if rid in R.idx.index and not AI.image_path(rid):
            i = int(R.idx[rid])
            try:
                ings = ast.literal_eval(info["ingredients"].iat[i])
            except Exception:
                ings = []
            todo.append((rid, S["names"][i], ings))
    AI.generate_images(todo)
    return {str(r): img_url(r) for r in ids if img_url(r)}


def meta():
    rec = S["rec"]
    return {"diets": [{"key": d, "label": DIET[d][2], "unit": DIET[d][3], "limit": M.MEAL_DEFAULT[DIET[d][0]]} for d in DIET],
            "allergens": list(M.ALLERGENS), "cats": [c for c, _ in CATS], "ai": AI.ai_on(),
            "n_recipes": int(len(rec)), "n_reviews": int(rec["n_reviews"].sum())}


def demo_user(uid):
    h = S["hist"]
    h = h[h["user_id"] == uid].sort_values("date")
    return {"history": [[int(a), int(b)] for a, b in zip(h["recipe_id"], h["rating"])],
            "names": {str(int(a)): title(S["names"][int(S["R"].idx[a])]) for a in h["recipe_id"] if a in S["R"].idx.index}}


def names_of(ids):
    R = S["R"]
    kn = ko_names(ids)
    return {str(r): {"name": title(S["names"][int(R.idx[r])]), "ko": kn[r].get("ko_name"),
                     "emoji": AI.emoji_for(S["names"][int(R.idx[r])]), "img": img_url(r)}
            for r in ids if r in R.idx.index}


# ── HTTP ───────────────────────────────────────────────────
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if ctype.startswith("image/") else "no-store")  # 화면 파일은 항상 새로 읽게
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)
                                    ).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, open(os.path.join(HERE, "web", "index.html"), "rb").read(), "text/html; charset=utf-8")
            elif u.path == "/api/meta":
                self._json(meta())
            elif u.path == "/api/recipe":
                self._json(detail(int(q["id"][0]), q))
            elif u.path == "/api/demo_user":
                self._json(demo_user(int(q.get("id", ["401320"])[0])))
            elif u.path.startswith("/img/") and u.path.endswith(".jpg"):
                p = AI.image_path(int(os.path.basename(u.path)[:-4]))
                if p:
                    self._send(200, open(p, "rb").read(), "image/jpeg")
                else:
                    self._send(404, b"", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/api/recommend":
                self._json(recommend(body))
            elif u.path == "/api/names":
                self._json(names_of([int(x) for x in body.get("ids", [])]))
            elif u.path == "/api/ai/describe":
                self._json(ai_fill([int(x) for x in body.get("ids", [])]) if AI.ai_on() else {})
            elif u.path == "/api/ai/images":
                self._json(ai_images([int(x) for x in body.get("ids", [])]) if AI.ai_on() else {})
            elif u.path == "/api/ai/steps":
                rid = int(body["id"])
                i = int(S["R"].idx[rid])
                try:
                    steps = ast.literal_eval(S["info"]["steps"].iat[i])
                except Exception:
                    steps = []
                self._json({"steps": AI.translate_steps(rid, steps) if AI.ai_on() else None})
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    load()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://localhost:{a.port}"
    print(f"\n[웹] 열림 → {url}   (끄려면 이 창에서 Ctrl + C)\n", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()