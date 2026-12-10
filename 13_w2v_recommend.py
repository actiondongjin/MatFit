"""
13단계: Word2Vec 레시피 벡터 + 코사인 유사도 추천

파이프라인 그림의 ⑥→④ 개인화 루프를 코드로 옮긴 것.

  1. 레시피를 벡터로 만든다 (두 가지)
     · 재료 벡터 (ingredient2vec)  레시피 재료 목록을 문장처럼 보고 Word2Vec 학습
                                    → 레시피 = 재료 벡터의 IDF 가중 평균
                                    리뷰가 없는 새 레시피도 벡터가 생긴다
     · 행동 벡터 (item2vec)         한 사용자가 좋게 평가한 레시피들을 한 문장으로 보고 학습
                                    → "같은 사람이 좋아한 레시피"끼리 가까워진다
                                    리뷰 3건 이상인 레시피만 생긴다
  2. 사용자 취향 벡터 = 히스토리 레시피 벡터의 가중합 (별점 5 → +2, 4 → +1, 3 → 0, 2 이하 → 음수)
  3. 검색어 + 식이 제약으로 후보를 거른다 (나트륨·칼로리·당 상한, 피할 재료)
  4. 점수 = 취향 유사도(코사인) + 맛 보존(“싱겁다” 적음) + 별점  →  상위 k개

  평가: 사용자별 마지막 고평가 레시피를 숨기고 맞히는지 (leave-last-out, Hit@10 · NDCG@10)
        인기순 · 별점순 · 재료 벡터 · 행동 벡터 · 혼합을 비교

입력
  data/RAW_recipes.csv, data/RAW_interactions.csv

출력
  out/w2v_eval.txt          ★ 평가 결과 + 데모 추천 (이 파일을 보내주면 됨)
  out/w2v_eval.csv          방법별 Hit@10 · NDCG@10
  out/w2v_ingr.model        재료 Word2Vec
  out/w2v_item.model        행동 Word2Vec
  out/recipe_vecs.npz       레시피 벡터 (앱에서 바로 쓰기용)

실행
  pip install gensim
  python 13_w2v_recommend.py                                   학습 + 평가 + 데모
  python 13_w2v_recommend.py --load --query "chicken curry" --diet 저염,저당
  python 13_w2v_recommend.py --load --history "12345:5,67890:4" --query curry --diet 저염 --sodium-max 500 --avoid 땅콩,우유
  python 13_w2v_recommend.py --nrows 300000                    메모리가 부족할 때
"""

import argparse
import ast
import json
import math
import os
import re
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
# 어디서 실행하든(VS Code ▶ 버튼 포함) 이 파일이 있는 폴더 기준으로 data/ · out/ 을 찾는다
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("out", exist_ok=True)

try:
    from gensim.models import Word2Vec
    from gensim.models.callbacks import CallbackAny2Vec
except ImportError:
    raise SystemExit("gensim 이 필요합니다:  pip install gensim")

T0 = time.time()


def log(msg):
    """경과 시간과 함께 바로 출력 (버퍼링 없이)."""
    m, sec = divmod(int(time.time() - T0), 60)
    print(f"[{m:02d}:{sec:02d}] {msg}", flush=True)


def bar(i, n, label, every):
    """반복문 진행률. every 번마다 한 줄."""
    if i % every == 0 or i == n:
        log(f"   {label} {i:,}/{n:,} ({i / max(n, 1) * 100:4.0f}%)")


class EpochLog(CallbackAny2Vec):
    def __init__(self, name, total):
        self.name, self.total, self.ep, self.t = name, total, 0, time.time()

    def on_epoch_end(self, model):
        self.ep += 1
        dt = time.time() - self.t
        left = dt / self.ep * (self.total - self.ep)
        log(f"   {self.name} epoch {self.ep}/{self.total} · 남은 시간 약 {left:.0f}초")

NUTRITION_COLS = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv",
                  "protein_pdv", "satfat_pdv", "carbs_pdv"]
SODIUM_DV_MG = 2300
SUGAR_DV_G = 50
POS_RATING = 4                     # 이 별점 이상이면 "좋아함"

# 식이 제약을 고르면 먼저 들어가는 기본 상한 (1인분 기준, 사용자가 바꿀 수 있음)
#   나트륨  FDA "low sodium" 표시 기준: 1회 제공량당 140mg 이하
#   당류    FDA 에는 "저당" 정의가 없어 WHO 기준 사용: 유리당 하루 50g(열량 10%) ÷ 3끼
#   칼로리  영양성분표 %DV 기준 하루 2,000kcal ÷ 3끼
MEALS_PER_DAY = 3
MEAL_DEFAULT = {"sodium_mg": 140,
                "sugar_g": round(50 / MEALS_PER_DAY),      # 17g
                "kcal": round(2000 / MEALS_PER_DAY)}       # 667kcal
# 맛 만족도: 고른 제약 때문에 생기기 쉬운 맛 변화를 그 맛 축의 JAR 점수로 본다 (양방향)
#   JAR −2~+2 (02_label.py 의 out/labeled_rule.csv) · 0 = 딱 적당
TASTE_AXES = {   # 축: (한글, − 쪽 불만, + 쪽 불만)
    "salty": ("짠맛", "싱겁다", "너무 짜다"),
    "sweet": ("단맛", "덜 달다", "너무 달다"),
    "rich": ("기름짐", "밋밋하다", "느끼하다"),
    "dryness": ("촉촉함", "질척하다", "퍽퍽하다"),
}
DIET_AXES = {"sodium_mg": ["salty"], "sugar_g": ["sweet"], "kcal": ["rich", "dryness"]}
LABELS_PATH = "out/labeled_rule.csv"

# ── 최종 추천 설정 (16 · 17 · 18단계 실험으로 정함) ──
#   순위  = (1 − 행동비중) · 재료 유사도 + 행동비중 · 행동 유사도 + λ · 인기도(log 리뷰 수)   (모두 후보 안에서 표준화)
#           17단계 R1: 평가 사용자 절반으로 고른 값 (행동 25%, λ = 1.0) → 나머지 절반 · 전체 순위에서 확인
#   맛 만족도는 순위에 넣지 않고 표시용 (16단계 E6 · 18단계: 고르는 행동을 거의 설명하지 못함)
#   맛 만족도 값은 재료가 비슷한 레시피에서 빌려 온 값 (17단계 R2 → out/taste_smoothed.csv)
FINAL_W_ITEM = 0.25
FINAL_LAMBDA = 1.0
FINAL_CFG = {"lam": FINAL_LAMBDA}     # --lam 으로 바꿀 수 있음 (작을수록 개인화 ↑, 클수록 인기 레시피 ↑)
DIET_MOD = {"sodium_mg": "소금 줄임", "sugar_g": "설탕 줄임", "kcal": "지방 줄임"}
DIET_SUB_ITEMS = {   # 15_substitute.py 와 같은 정의
    "sodium_mg": ["salt", "soy sauce", "chicken broth", "beef broth", "stock", "bacon", "ham", "sausage"],
    "sugar_g": ["sugar", "white sugar", "brown sugar", "powdered sugar", "honey", "maple syrup", "molasses"],
    "kcal": ["butter", "oil", "vegetable oil", "cream", "heavy cream", "sour cream", "cream cheese",
             "mayonnaise", "whole milk", "ground beef", "bacon"],
}

DIET_KEY = {"저염": "sodium_mg", "저염식": "sodium_mg", "lowsodium": "sodium_mg",
            "저당": "sugar_g", "lowsugar": "sugar_g",
            "다이어트": "kcal", "diet": "kcal"}

# 12_target_check.py 와 같은 정의
BLAND = (r"\b(?:bland|tasteless|flavou?rless|no flavou?r|lack(?:ed|ing|s)? (?:in )?flavou?r|"
         r"needs? (?:a (?:bit|little|lot) )?(?:more )?salt|needed (?:a (?:bit|little|lot) )?(?:more )?salt|"
         r"under-?salted|under-?seasoned|not salty enough|could use (?:some |more )?salt|"
         r"needs? (?:more )?seasoning|needed (?:more )?seasoning)\b")
BLAND_NEG = (r"\b(?:not|never|wasn'?t|isn'?t|aren'?t|weren'?t|far from|anything but|no way)\s+"
             r"(?:\w+\s+){0,2}(?:bland|tasteless|flavou?rless)\b")

ALLERGENS = {
    "땅콩": r"\b(?:peanut\w*|groundnut\w*|arachis|satay)\b",
    "견과류": r"\b(?:almond\w*|walnut\w*|pecan\w*|cashew\w*|pistachio\w*|hazelnut\w*|macadamia\w*|"
             r"pine nuts?|brazil nuts?|nuts?)\b",
    "우유": r"\b(?:milk|butter|buttermilk|cream|cheese\w*|yogurt|yoghurt|ghee|whey|casein\w*|"
           r"sour cream|half-and-half|parmesan|mozzarella|cheddar|ricotta)\b",
    "달걀": r"\b(?:eggs?|egg whites?|egg yolks?|mayonnaise|mayo|meringue)\b",
    "밀(글루텐)": r"\b(?:flour|wheat|bread\w*|pasta|spaghetti|macaroni|noodles?|couscous|"
               r"barley|rye|semolina|cracker\w*|tortillas?|pie crust|biscuit\w*|panko|soy sauce)\b",
    "대두": r"\b(?:soy\w*|tofu|edamame|miso|tempeh|soybean\w*|tamari)\b",
    "갑각류·조개": r"\b(?:shrimp\w*|prawn\w*|crab\w*|lobster\w*|crawfish|crayfish|clams?|mussels?|"
                  r"oysters?|scallops?)\b",
    "생선": r"\b(?:fish|salmon|tuna|cod|tilapia|halibut|anchov\w*|sardine\w*|trout|haddock|"
            r"mackerel|catfish|snapper|fish sauce|worcestershire)\b",
    "참깨": r"\b(?:sesame\w*|tahini)\b",
}
# --avoid 에 짧게 쓸 수 있는 별칭
ALLERGEN_ALIAS = {"밀": "밀(글루텐)", "글루텐": "밀(글루텐)", "갑각류": "갑각류·조개", "조개": "갑각류·조개",
                  "peanut": "땅콩", "nut": "견과류", "milk": "우유", "dairy": "우유", "egg": "달걀",
                  "gluten": "밀(글루텐)", "wheat": "밀(글루텐)", "soy": "대두", "shellfish": "갑각류·조개",
                  "fish": "생선", "sesame": "참깨"}
# 한글 검색어 → Food.com 영어 레시피 이름
TAG_KO = {"디저트": "desserts", "후식": "desserts", "메인": "main-dish", "아침": "breakfast",
          "빵": "breads", "샐러드": "salads", "수프": "soups-stews", "간식": "snacks", "반찬": "side-dishes"}
QUERY_KO = {"치킨": "chicken", "닭": "chicken", "카레": "curry", "커리": "curry", "소고기": "beef",
            "돼지고기": "pork", "새우": "shrimp", "파스타": "pasta", "스튜": "stew", "수프": "soup",
            "샐러드": "salad", "볶음밥": "fried rice", "국수": "noodle", "연어": "salmon", "두부": "tofu",
            "피자": "pizza", "버거": "burger", "타코": "taco", "쿠키": "cookie", "케이크": "cake"}


# ── 데이터 ───────────────────────────────────────────────────
def parse_list(s):
    if not isinstance(s, str):
        return []
    try:
        v = ast.literal_eval(s)
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else []
    except Exception:
        return [a or b for a, b in re.findall(r"'([^']+)'|\"([^\"]+)\"", s)]


def parse_nutrition(df):
    def one(s):
        try:
            v = ast.literal_eval(s)
            return v if isinstance(v, list) and len(v) == 7 else [np.nan] * 7
        except Exception:
            return [np.nan] * 7
    arr = np.array([one(s) for s in df["nutrition"].fillna("")], dtype=float)
    for i, c in enumerate(NUTRITION_COLS):
        df[c] = arr[:, i]
    return df


def ing_token(x):
    return re.sub(r"\s+", "_", x.strip().lower())


def load(nrows):
    log("[1/5] 레시피 로딩...")
    rec = pd.read_csv("data/RAW_recipes.csv", usecols=["id", "name", "tags", "nutrition", "ingredients"])
    log(f"   레시피 {len(rec):,}개 읽음 · 영양·재료 파싱 중")
    rec = parse_nutrition(rec)
    rec["name"] = rec["name"].fillna("").astype(str)
    rec["tags"] = rec["tags"].fillna("").astype(str).str.lower()
    rec["sodium_mg"] = rec["sodium_pdv"] / 100 * SODIUM_DV_MG
    rec["sugar_g"] = rec["sugar_pdv"] / 100 * SUGAR_DV_G
    rec["ing_list"] = rec["ingredients"].apply(lambda s: [ing_token(x) for x in parse_list(s)])
    rec["ing_text"] = rec["ing_list"].apply(lambda L: " ".join(L).replace("_", " "))
    rec["nutri_ok"] = rec["calories"].between(1, 5000) & rec["sodium_pdv"].between(0, 1000)
    rec = rec.drop(columns=["nutrition", "ingredients"]).reset_index(drop=True)

    log("[2/5] 리뷰 로딩...")
    kw = {"usecols": ["user_id", "recipe_id", "date", "rating", "review"]}
    if nrows:
        kw["nrows"] = nrows
    rv = pd.read_csv("data/RAW_interactions.csv", **kw)
    rv = rv[rv["recipe_id"].isin(rec["id"])].copy()
    rv["date"] = pd.to_datetime(rv["date"], errors="coerce")
    log(f"   리뷰 {len(rv):,}건 읽음 · “싱겁다” 표현 찾는 중")
    text = rv["review"].fillna("").astype(str).str.lower()
    flags, step = [], 100_000
    for a in range(0, len(text), step):
        t = text.iloc[a:a + step]
        flags.append(t.str.contains(BLAND, regex=True) & ~t.str.contains(BLAND_NEG, regex=True))
        bar(min(a + step, len(text)), len(text), "리뷰 검사", step)
    rv["bland"] = pd.concat(flags) if flags else False
    rv = rv.drop(columns=["review"])
    # JAR 라벨 붙이기 (02_label.py 결과가 있으면). 없으면 짠맛만 “싱겁다” 표현으로 대신한다
    if os.path.exists(LABELS_PATH):
        cols = ["user_id", "recipe_id"] + list(TASTE_AXES)
        lab = pd.read_csv(LABELS_PATH, usecols=lambda c: c in cols)
        lab = lab.drop_duplicates(["user_id", "recipe_id"])
        rv = rv.merge(lab, on=["user_id", "recipe_id"], how="left")
        cov = ", ".join(f"{TASTE_AXES[a][0]} {rv[a].notna().sum():,}" for a in TASTE_AXES if a in rv)
        log(f"   JAR 라벨 연결: {cov}")
    else:
        log(f"   {LABELS_PATH} 없음 → 맛 만족도는 “싱겁다” 표현으로만 계산 (02_label.py 를 먼저 돌리면 4개 축)")
    rv = rv.sort_values(["user_id", "date"]).reset_index(drop=True)
    return rec, rv


def split_last_out(rv, n_users, min_pos, seed):
    """사용자마다 가장 최근 고평가 리뷰 1건을 테스트로 뺀다."""
    pos = rv[rv["rating"] >= POS_RATING]
    cnt = pos.groupby("user_id").size()
    users = cnt[cnt >= min_pos].index.to_numpy()
    rng = np.random.default_rng(seed)
    if n_users and len(users) > n_users:
        users = rng.choice(users, n_users, replace=False)
    last = pos[pos["user_id"].isin(users)].groupby("user_id").tail(1)
    train = rv.drop(index=last.index)
    return train, last


def recipe_stats(rec, rv):
    """레시피별 별점(베이지안 평균)과 맛 보존 점수(“싱겁다” 비율, 전체 비율 쪽으로 당김)."""
    rated = rv[rv["rating"] > 0]
    mu = rated["rating"].mean()
    g = rated.groupby("recipe_id")["rating"].agg(["sum", "count"])
    m = 10
    rating = ((g["sum"] + mu * m) / (g["count"] + m)).reindex(rec["id"]).fillna(mu)

    b = rv.groupby("recipe_id")["bland"].agg(["sum", "count"])
    p0 = rv["bland"].mean()
    m2 = 20
    bland = ((b["sum"] + p0 * m2) / (b["count"] + m2)).reindex(rec["id"]).fillna(p0)

    rec["n_reviews"] = rv.groupby("recipe_id").size().reindex(rec["id"]).fillna(0).astype(int).to_numpy()
    rec["rating_bayes"] = rating.to_numpy()
    rec["bland_rate"] = bland.to_numpy()
    rec["bland_n"] = b["sum"].reindex(rec["id"]).fillna(0).astype(int).to_numpy()

    # 맛 축별 JAR: 딱 적당(0) 비율 · 부족(−) 비율 · 과함(+) 비율. 리뷰가 적으면 전체 비율 쪽으로 당긴다
    m3 = 10
    for a in TASTE_AXES:
        if a in rv.columns and rv[a].notna().sum() > 0:
            v = rv.dropna(subset=[a])
            grp = v.groupby("recipe_id")[a]
            n = grp.size().reindex(rec["id"]).fillna(0)
            for name, cond in (("jr", v[a] == 0), ("low", v[a] < 0), ("high", v[a] > 0)):
                k = cond.groupby(v["recipe_id"]).sum().reindex(rec["id"]).fillna(0)
                p = cond.mean()
                rec[f"{name}_{a}"] = ((k + p * m3) / (n + m3)).to_numpy()
            rec[f"n_{a}"] = n.astype(int).to_numpy()
        elif a == "salty":                       # 라벨이 없을 때: 싱겁다 = 짠맛 부족
            rec["jr_salty"] = 1 - rec["bland_rate"]
            rec["low_salty"] = rec["bland_rate"]
            rec["high_salty"] = np.nan
            rec["n_salty"] = rec["n_reviews"]
    # 17단계 R2 결과가 있으면 '딱 적당' 비율을 재료 이웃에서 빌려 온 값으로 바꾼다 (표시용)
    if os.path.exists("out/taste_smoothed.csv") and USE_SMOOTHED[0]:
        sm = pd.read_csv("out/taste_smoothed.csv").set_index("recipe_id").reindex(rec["id"])
        for a in TASTE_AXES:
            if f"jr_{a}" in sm.columns:
                rec[f"jr_{a}"] = sm[f"jr_{a}"].fillna(pd.Series(rec[f"jr_{a}"].to_numpy(), index=sm.index)).to_numpy() \
                    if f"jr_{a}" in rec.columns else sm[f"jr_{a}"].to_numpy()
    axes = [a for a in TASTE_AXES if f"jr_{a}" in rec.columns]
    rec["taste_all"] = rec[[f"jr_{a}" for a in axes]].mean(axis=1)
    return rec


USE_SMOOTHED = [False]       # main 에서 데모 직전에 켠다 (평가 · 학습에는 쓰지 않음: 전체 기간 라벨로 만든 값이라)


# ── 벡터 학습 ────────────────────────────────────────────────
def normalize(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    n[n == 0] = 1
    return M / n


def train_ingredient(rec, dim, epochs, seed):
    sents = [L for L in rec["ing_list"] if len(L) >= 2]
    log(f"   재료 문장 {len(sents):,}개로 학습")
    w2v = Word2Vec(sents, vector_size=dim, window=40, min_count=5, sg=1, negative=10,
                   sample=1e-3, epochs=epochs, workers=os.cpu_count() or 4, seed=seed,
                   callbacks=[EpochLog("재료", epochs)])
    # IDF: salt · butter 처럼 어디에나 들어가는 재료의 비중을 낮춘다
    df = pd.Series([t for L in rec["ing_list"] for t in set(L)]).value_counts()
    idf = np.log(len(rec) / df)
    M = np.zeros((len(rec), dim), dtype=np.float32)
    for i, L in enumerate(rec["ing_list"]):
        bar(i + 1, len(rec), "레시피 벡터", 50_000)
        vs, ws = [], []
        for t in L:
            if t in w2v.wv:
                vs.append(w2v.wv[t])
                ws.append(idf.get(t, 1.0))
        if vs:
            M[i] = np.average(vs, axis=0, weights=ws)
    return w2v, normalize(M)


def train_item(rec, train, dim, epochs, seed):
    pos = train[train["rating"] >= POS_RATING]
    rng = np.random.default_rng(seed)
    sents = []
    for _, s in pos.groupby("user_id")["recipe_id"]:
        if len(s) >= 2:
            L = [str(x) for x in s.to_numpy()]
            rng.shuffle(L)            # 순서보다 "같이 좋아했다"가 중요해서 섞는다
            sents.append(L)
    log(f"   사용자 문장 {len(sents):,}개로 학습")
    w2v = Word2Vec(sents, vector_size=dim, window=50, min_count=3, sg=1, negative=10,
                   sample=1e-4, epochs=epochs, workers=os.cpu_count() or 4, seed=seed,
                   callbacks=[EpochLog("행동", epochs)])
    M = np.zeros((len(rec), dim), dtype=np.float32)
    has = np.zeros(len(rec), dtype=bool)
    for i, rid in enumerate(rec["id"].astype(str)):
        if rid in w2v.wv:
            M[i] = w2v.wv[rid]
            has[i] = True
    return w2v, normalize(M), has, len(sents)


# ── 추천 ────────────────────────────────────────────────────
FEATURES = ["재료 유사도", "행동 유사도", "행동 벡터 있음", "맛 만족도", "평균 별점"]


def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


class Recommender:
    def __init__(self, rec, ingr, item, has_item, w_item=0.5):
        self.rec = rec
        self.ingr = ingr
        self.item = item
        self.has = has_item
        self.w_item = w_item
        self.idx = pd.Series(np.arange(len(rec)), index=rec["id"].to_numpy())
        self.pop = rec["n_reviews"].to_numpy()
        self.lw = None                     # 학습된 가중치 (learn_weights → out/weights.json)

    def taste(self, axes=None):
        """고른 제약의 맛 축에서 '딱 적당' 비율의 평균. 축을 안 고르면 전체 축 평균."""
        cols = [f"jr_{a}" for a in (axes or []) if f"jr_{a}" in self.rec.columns]
        return self.rec[cols].mean(axis=1).to_numpy() if cols else self.rec["taste_all"].to_numpy()

    def features(self, rows, w, cand, taste):
        """로지스틱 회귀에 쓰는 특징: 재료 유사도 · 행동 유사도 · 행동 벡터 유무 · 맛 만족도 · 별점."""
        p = self.profile(self.ingr, rows, w) if len(rows) else None
        keep = self.has[rows] if len(rows) else np.zeros(0, bool)
        q = self.profile(self.item, rows[keep], w[keep]) if len(rows) else None
        X = np.zeros((len(cand), len(FEATURES)))
        mean = self.lw["mean"] if self.lw else np.zeros(len(FEATURES))
        X[:, 0] = self.ingr[cand] @ p if p is not None else mean[0]
        if q is not None:
            X[:, 1] = np.where(self.has[cand], self.item[cand] @ q, 0.0)
            X[:, 2] = self.has[cand]
        else:
            X[:, 1], X[:, 2] = mean[1], mean[2]
        X[:, 3] = taste[cand]
        X[:, 4] = self.rec["rating_bayes"].to_numpy()[cand]
        return X

    def learned_score(self, rows, w, cand, taste):
        X = self.features(rows, w, cand, taste)
        Z = (X - self.lw["mean"]) / self.lw["std"]
        return Z @ self.lw["coef"]

    def rows(self, history):
        """history: [(recipe_id, rating), ...] → (행 번호, 가중치)"""
        rows, w = [], []
        for rid, r in history:
            if rid in self.idx.index:
                rows.append(int(self.idx[rid]))
                w.append(float(r) - 3 if r > 0 else 1.0)   # 별점 없음(0)은 약한 긍정
        return np.array(rows, dtype=int), np.array(w, dtype=float)

    def profile(self, M, rows, w):
        if len(rows) == 0:
            return None
        if (w > 0).sum() == 0:
            w = np.ones_like(w)
        p = (M[rows] * w[:, None]).sum(0)
        n = np.linalg.norm(p)
        return p / n if n else None

    def cosine(self, rows, w, cand, method="hybrid"):
        """후보 레시피와 사용자 취향 벡터의 코사인 유사도."""
        p = self.profile(self.ingr, rows, w)
        ci = self.ingr[cand] @ p if p is not None else np.zeros(len(cand))
        if method == "ingr":
            return ci
        keep = self.has[rows]
        q = self.profile(self.item, rows[keep], w[keep])
        if q is None:                       # 히스토리에 행동 벡터가 하나도 없으면
            return np.full(len(cand), -1.0) if method == "item" else ci
        cit = self.item[cand] @ q
        if method == "item":
            return np.where(self.has[cand], cit, -1.0)
        # 혼합: 두 유사도는 크기가 달라서(재료 0.7~0.9, 행동 0.1~0.4) 후보 안에서 표준화한 뒤 섞는다.
        # 행동 벡터가 없는 후보는 행동 점수를 평균(0)으로 둔다.
        has = self.has[cand]
        zi = zscore(ci)
        zt = np.zeros(len(cand))
        if has.sum() > 1:
            zt[has] = zscore(cit[has])
        return (1 - self.w_item) * zi + self.w_item * zt

    def candidates(self, query=None, sodium_max=None, kcal_max=None, sugar_max=None, avoid=(), exclude=(), tag=None):
        r = self.rec
        m = r["nutri_ok"].to_numpy().copy()
        if query:
            q = " ".join(QUERY_KO.get(t, t) for t in query.lower().split())
            for t in q.split():
                m &= r["name"].str.contains(rf"\b{re.escape(t)}", case=False, regex=True).to_numpy()
        if tag:   # Food.com 태그로 종류 제한 (예: cake 검색 시 desserts → 연어 케이크·크랩 케이크 제외)
            ok = np.zeros(len(r), bool)
            for t in tag.split(","):
                t = TAG_KO.get(t.strip(), t.strip().lower())
                ok |= r["tags"].str.contains(f"'{t}'", regex=False).to_numpy()
            m &= ok
        if sodium_max is not None:
            m &= (r["sodium_mg"] <= sodium_max).to_numpy()
        if kcal_max is not None:
            m &= (r["calories"] <= kcal_max).to_numpy()
        if sugar_max is not None:
            m &= (r["sugar_g"] <= sugar_max).to_numpy()
        for a in avoid:
            key = ALLERGEN_ALIAS.get(a, a)
            rx = ALLERGENS.get(key, rf"\b{re.escape(a)}\w*\b")
            m &= ~r["ing_text"].str.contains(rx, case=False, regex=True).to_numpy()
        cand = np.flatnonzero(m)
        if len(exclude):
            cand = np.setdiff1d(cand, exclude)
        return cand

    def final_score(self, rows, w, cand):
        """최종 순위 점수: 취향(재료 · 행동) + λ · 인기도. 기록이 없으면 인기도만."""
        lp = zscore(np.log1p(self.pop[cand].astype(float)))
        if len(rows) == 0:
            return lp
        p = self.profile(self.ingr, rows, w)
        ci = self.ingr[cand] @ p if p is not None else np.zeros(len(cand))
        keep = self.has[rows]
        q = self.profile(self.item, rows[keep], w[keep])
        zt = np.zeros(len(cand))
        if q is not None:
            hs = self.has[cand]
            if hs.sum() > 1:
                zt[hs] = zscore(self.item[cand[hs]] @ q)
        return (1 - FINAL_W_ITEM) * zscore(ci) + FINAL_W_ITEM * zt + FINAL_CFG["lam"] * lp

    def recommend(self, history, k=10, w_cos=0.6, w_taste=0.25, w_rating=0.15, min_reviews=0,
                  axes=None, scoring="final", **filters):
        rows, w = self.rows(history)
        cand = self.candidates(exclude=rows, **filters)
        if min_reviews:
            cand = cand[self.pop[cand] >= min_reviews]
        if len(cand) == 0:
            return pd.DataFrame()
        cos = self.cosine(rows, w, cand) if len(rows) else np.zeros(len(cand))
        taste = self.taste(axes)
        r = self.rec.iloc[cand]
        if scoring == "final":
            score = self.final_score(rows, w, cand)
        elif self.lw:
            # 가중치 = Food.com 별점으로 학습한 로지스틱 회귀 계수 (out/weights.json)
            score = self.learned_score(rows, w, cand, taste)
        else:
            # 학습된 가중치가 없을 때의 초기값: 세 점수를 후보 안 순위(0~1)로 바꿔 더한다
            pr = lambda x: pd.Series(x).rank(pct=True).to_numpy()
            wc = w_cos if len(rows) else 0.0
            score = wc * pr(cos) + w_taste * pr(taste[cand]) + w_rating * pr(r["rating_bayes"].to_numpy())
        top = np.argsort(-score)[:k]
        res = r.iloc[top][["id", "name", "sodium_mg", "calories", "sugar_g",
                           "n_reviews", "rating_bayes", "bland_rate", "bland_n"]].copy()
        res.insert(0, "score", score[top])
        res.insert(1, "cos", cos[top])
        res["taste"] = taste[cand[top]]
        main = (axes or ["salty"])[0]
        for c in ("low", "high", "n"):
            col = f"{c}_{main}"
            res[f"{c}_main"] = self.rec[col].to_numpy()[cand[top]] if col in self.rec else np.nan
        # 근거: 히스토리 중 가장 비슷한 레시피
        if len(rows):
            pos_rows = rows[w > 0] if (w > 0).any() else rows
            sims = self.ingr[cand[top]] @ self.ingr[pos_rows].T
            res["because"] = [self.rec["name"].iat[pos_rows[j]] for j in sims.argmax(1)]
        return res.reset_index(drop=True)

    def similar(self, rid, k=10, method="hybrid"):
        i = int(self.idx[rid])
        cand = np.setdiff1d(np.arange(len(self.rec)), [i])
        s = self.cosine(np.array([i]), np.array([2.0]), cand, method)
        top = np.argsort(-s)[:k]
        out = self.rec.iloc[cand[top]][["id", "name", "n_reviews"]].copy()
        out.insert(0, "cos", s[top])
        return out.reset_index(drop=True)


# ── 평가 ────────────────────────────────────────────────────
EVAL_MODES = ("uniform", "pop")
EVAL_METHODS = ["random", "popular", "rating", "ingr", "item", "hybrid", "hybrid+pop", "final", "learned"]


def evaluate(R, train, test, n_neg, seed, k=10):
    """숨긴 레시피 1개 + 오답 n_neg 개 중에서 숨긴 것을 몇 등에 올리나.

    오답 뽑는 법 두 가지
      uniform  리뷰가 1건 이상인 레시피에서 균등하게 → 오답 대부분이 리뷰 1~2건짜리라 인기순이 유리
      pop      리뷰 수에 비례해서 → 인기 있는 오답끼리 겨루게 해 '취향을 맞혔나'를 본다
    """
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(R.pop > 0)
    pw = R.pop[pool].astype(float)
    pw /= pw.sum()
    logpop = np.log1p(R.pop.astype(float))
    taste_all = R.taste(None)
    log("   사용자 히스토리 정리 중")
    hist = train.groupby("user_id")[["recipe_id", "rating"]].apply(lambda d: list(zip(d.recipe_id, d.rating)))
    res = {(mode, m): ([], []) for mode in EVAL_MODES for m in EVAL_METHODS}
    log(f"   테스트 사용자 {len(test):,}명 채점")
    for n_done, (_, t) in enumerate(test.iterrows(), 1):
        bar(n_done, len(test), "평가", 1000)
        h = hist.get(t.user_id, [])
        rows, w = R.rows(h)
        if len(rows) == 0 or t.recipe_id not in R.idx.index:
            continue
        target = int(R.idx[t.recipe_id])
        for mode in ("uniform", "pop"):
            neg = rng.choice(pool, n_neg + len(rows) + 20, replace=False, p=pw if mode == "pop" else None)
            neg = np.setdiff1d(neg, np.append(rows, target))
            neg = rng.permutation(neg)[:n_neg]
            cand = np.append(target, neg)
            hyb = R.cosine(rows, w, cand, "hybrid")
            sc = {
                "random": rng.random(len(cand)),
                "popular": R.pop[cand].astype(float),
                "rating": R.rec["rating_bayes"].to_numpy()[cand],
                "ingr": R.cosine(rows, w, cand, "ingr"),
                "item": R.cosine(rows, w, cand, "item"),
                "hybrid": hyb,
                "hybrid+pop": zscore(hyb) + zscore(logpop[cand]),
                "final": R.final_score(rows, w, cand),
            }
            if R.lw:
                sc["learned"] = R.learned_score(rows, w, cand, taste_all)
            for m, sv in sc.items():
                sv = sv + rng.random(len(sv)) * 1e-9          # 동점 처리
                rank = int((sv > sv[0]).sum())                # 0 = 1등
                res[(mode, m)][0].append(rank < k)
                res[(mode, m)][1].append(1 / math.log2(rank + 2) if rank < k else 0.0)
    out = []
    for m in EVAL_METHODS:
        if not res[(EVAL_MODES[0], m)][0]:
            continue
        row = {"method": m}
        for mode in ("uniform", "pop"):
            hh, nn = res[(mode, m)]
            row[f"hit@{k}_{mode}"] = np.mean(hh) if hh else np.nan
            row[f"ndcg@{k}_{mode}"] = np.mean(nn) if nn else np.nan
            row["n"] = len(hh)
        out.append(row)
    return pd.DataFrame(out)



# ── 가중치 학습 (로지스틱 회귀) ─────────────────────────────────
def fit_logistic(X, y, l2=1e-2, iters=50):
    """뉴턴법 로지스틱 회귀. 두 클래스를 같은 비중으로 본다(별점이 4~5점에 몰려 있어서)."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    sw = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
    beta = np.zeros(d + 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ beta, -30, 30)))
        g = Xb.T @ (sw * (p - y)) / n
        g[1:] += l2 * beta[1:]
        H = (Xb * (sw * p * (1 - p))[:, None]).T @ Xb / n
        H[1:, 1:] += l2 * np.eye(d)
        step = np.linalg.solve(H + 1e-9 * np.eye(d + 1), g)
        beta -= step
        if np.abs(step).max() < 1e-6:
            break
    return beta


def auc(score, y):
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def learn_weights(rec, rv, ingr, args, exclude_users=()):
    """추천 점수의 비중을 데이터로 정한다.

    정답    뒤 시기(마지막 20%) 리뷰의 별점이 4 이상인가
    입력    그 사용자의 앞 시기 기록으로 만든 취향과의 유사도, 레시피의 맛 만족도 · 평균 별점
    누수 방지  행동 벡터 · 맛 만족도 · 평균 별점은 모두 앞 시기 리뷰로만 다시 계산한다
    """
    log("[가중치] 시간으로 나누기 (앞 80% → 학습 재료, 뒤 20% → 정답)")
    d = rv.dropna(subset=["date"])
    cut = d["date"].quantile(0.8)
    early, late = d[d["date"] <= cut], d[d["date"] > cut]
    late = late[(late["rating"] > 0) & ~late["user_id"].isin(set(exclude_users))]
    log(f"   기준 날짜 {cut.date()} · 앞 {len(early):,}건 · 뒤(별점 있음) {len(late):,}건")

    rec_e = recipe_stats(rec.copy(), early)
    log("[가중치] 앞 시기 리뷰로 행동 벡터 다시 학습")
    _, item_e, has_e, _ = train_item(rec_e, early, args.dim, max(3, args.epochs // 2), args.seed)
    Re = Recommender(rec_e, ingr, item_e, has_e, args.w_item)
    taste = Re.taste(None)

    hist = early.groupby("user_id")[["recipe_id", "rating"]].apply(lambda g: list(zip(g.recipe_id, g.rating)))
    late = late[late["user_id"].isin(hist.index) & late["recipe_id"].isin(Re.idx.index)]
    if len(late) > args.lr_samples:
        late = late.sample(args.lr_samples, random_state=args.seed)
    log(f"   학습 표본 {len(late):,}건 (앞 시기 기록이 있는 사용자)")
    X, y, users = [], [], []
    for n_done, t in enumerate(late.itertuples(index=False), 1):
        bar(n_done, len(late), "특징 계산", 10000)
        rows, w = Re.rows(hist[t.user_id])
        if len(rows) == 0:
            continue
        X.append(Re.features(rows, w, np.array([int(Re.idx[t.recipe_id])]), taste)[0])
        y.append(int(t.rating >= POS_RATING))
        users.append(t.user_id)
    X, y, users = np.array(X), np.array(y), np.array(users)
    if len(y) < 200 or y.min() == y.max():
        log("   표본이 부족하거나 한쪽 정답만 있어 가중치 학습을 건너뜀")
        return None

    # 사용자 단위로 80/20 나눠 성능 확인
    rng = np.random.default_rng(args.seed)
    uu = np.unique(users)
    test_u = set(rng.choice(uu, max(1, len(uu) // 5), replace=False))
    te = np.array([u in test_u for u in users])
    mean, std = X[~te].mean(0), X[~te].std(0)
    std[std == 0] = 1
    Z = (X - mean) / std
    beta = fit_logistic(Z[~te], y[~te])
    a_test = auc(Z[te] @ beta[1:], y[te]) if te.sum() and 0 < y[te].mean() < 1 else float("nan")
    a_base = auc(Z[te][:, 4], y[te]) if te.sum() and 0 < y[te].mean() < 1 else float("nan")
    # 최종 계수는 전체 표본으로 다시 학습
    mean, std = X.mean(0), X.std(0)
    std[std == 0] = 1
    beta = fit_logistic((X - mean) / std, y)
    lw = {"features": FEATURES, "mean": mean.tolist(), "std": std.tolist(),
          "coef": beta[1:].tolist(), "intercept": float(beta[0]),
          "auc_test": float(a_test), "auc_rating_only": float(a_base),
          "n": int(len(y)), "pos_rate": float(y.mean()), "cutoff": str(cut.date())}
    with open("out/weights.json", "w", encoding="utf-8") as f:
        json.dump(lw, f, ensure_ascii=False, indent=1)
    return lw


def load_weights():
    if not os.path.exists("out/weights.json"):
        return None
    with open("out/weights.json", encoding="utf-8") as f:
        lw = json.load(f)
    for k in ("mean", "std", "coef"):
        lw[k] = np.array(lw[k])
    return lw


def weights_report(lw, say):
    say("\n── 추천 점수 가중치 (로지스틱 회귀로 학습) ──")
    say(f"  정답: {lw['cutoff']} 이후 리뷰의 별점 4 이상 여부 · 표본 {lw['n']:,}건 (좋아함 {lw['pos_rate'] * 100:.0f}%)")
    coef = np.array(lw["coef"])
    share = np.abs(coef) / np.abs(coef).sum()
    for f, c, sh in zip(lw["features"], coef, share):
        say(f"  {f:<12}계수 {c:+.3f}   비중 {sh * 100:4.1f}%")
    say(f"  AUC (처음 보는 사용자 20%)  학습 가중치 {lw['auc_test']:.3f} · 평균 별점만 {lw['auc_rating_only']:.3f}")
    say("  계수는 특징을 표준화한 뒤 학습해서 크기끼리 비교할 수 있다 (+ = 클수록 좋아함)")

# ── 실행 ────────────────────────────────────────────────────
def parse_history(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        rid, _, r = part.partition(":")
        out.append((int(rid), float(r or 5)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrows", type=int, default=0, help="리뷰 상위 N건만 (0=전체)")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--w-item", type=float, default=0.5, help="혼합 시 행동 벡터 비중 (0~1)")
    ap.add_argument("--eval-users", type=int, default=5000)
    ap.add_argument("--min-pos", type=int, default=5, help="평가 사용자 최소 고평가 수")
    ap.add_argument("--neg", type=int, default=99)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--load", action="store_true", help="저장된 벡터로 추천만 (학습·평가 생략)")
    # 데모 추천
    ap.add_argument("--user", type=int, help="이 사용자의 히스토리로 추천")
    ap.add_argument("--history", type=str, help='새 사용자 히스토리 "레시피id:별점,..."')
    ap.add_argument("--query", type=str, default="cookie")
    ap.add_argument("--tag", type=str, default=None,
                    help="요리 종류 태그 (디저트/메인/아침/빵/샐러드/수프/간식/반찬 또는 Food.com 태그, 쉼표로 여러 개 = 하나라도)")
    ap.add_argument("--diet", type=str, default="저당",
                    help="식이 제약 여러 개: 저염,저당,다이어트 → 한 끼 권장량이 기본 상한으로 들어감 ('' = 없음)")
    ap.add_argument("--sodium-max", type=float, help=f"나트륨 상한 mg (저염 기본 {MEAL_DEFAULT['sodium_mg']})")
    ap.add_argument("--kcal-max", type=float, help=f"칼로리 상한 (다이어트 기본 {MEAL_DEFAULT['kcal']})")
    ap.add_argument("--sugar-max", type=float, help=f"당류 상한 g (저당 기본 {MEAL_DEFAULT['sugar_g']})")
    ap.add_argument("--avoid", type=str, default="", help="피할 재료: 땅콩,우유 / peanut,dairy / 아무 재료명")
    ap.add_argument("--min-reviews", type=int, default=3, help="추천 후보 최소 리뷰 수")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=FINAL_LAMBDA,
                    help="인기도 비중 λ (기본 1.0 = 정확도 최적, 0.25 = 어려운 시험 최적 · 개인화 강함)")
    ap.add_argument("--learn", action="store_true", help="로지스틱 회귀 가중치 학습도 돌린다 (최종 순위에는 쓰지 않음, 비교용)")
    ap.add_argument("--lr-samples", type=int, default=60000, help="가중치 학습 표본 수 상한")
    args = ap.parse_args()
    FINAL_CFG["lam"] = args.lam

    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(str(s))

    rec, rv = load(args.nrows)

    if args.load:
        z = np.load("out/recipe_vecs.npz")
        rec = rec.set_index("id").loc[z["ids"]].reset_index()
        train = rv
        ingr, item, has = z["ingr"], z["item"], z["has_item"]
        rec = recipe_stats(rec, rv)
        R = Recommender(rec, ingr, item, has, args.w_item)
        R.lw = load_weights() if args.learn else None
    else:
        train, test = split_last_out(rv, args.eval_users, args.min_pos, args.seed)
        log("   레시피별 별점 · 맛 축별 JAR 비율 계산")
        rec = recipe_stats(rec, train)

        log("[3/5] 재료 Word2Vec 학습...")
        w_ing, ingr = train_ingredient(rec, args.dim, args.epochs, args.seed)
        log("[4/5] 행동 Word2Vec(item2vec) 학습...")
        w_item, item, has, n_sent = train_item(rec, train, args.dim, args.epochs, args.seed)
        w_ing.save("out/w2v_ingr.model")
        w_item.save("out/w2v_item.model")
        np.savez_compressed("out/recipe_vecs.npz", ids=rec["id"].to_numpy(), ingr=ingr, item=item, has_item=has)
        R = Recommender(rec, ingr, item, has, args.w_item)

        say("═" * 78)
        say("Word2Vec + 코사인 유사도 추천")
        say("═" * 78)
        say(f"레시피 {len(rec):,} · 리뷰 {len(rv):,} · 학습 리뷰 {len(train):,} · 테스트 사용자 {len(test):,}")
        say(f"재료 어휘 {len(w_ing.wv):,}개 · 재료 벡터가 있는 레시피 {(np.abs(ingr).sum(1) > 0).sum():,}")
        say(f"행동 문장(사용자) {n_sent:,} · 행동 벡터가 있는 레시피 {has.sum():,} ({has.mean() * 100:.1f}%)")
        say(f"평균 “싱겁다” 비율 {rv['bland'].mean() * 100:.2f}%")
        say("\n── 맛 만족도 (맛 축별 JAR: 딱 적당 · 부족 · 과함) ──")
        for a, (ko, lo_w, hi_w) in TASTE_AXES.items():
            if a in train.columns and train[a].notna().any():
                v = train[a].dropna()
                say(f"  {ko:<6} 라벨 {len(v):>8,}건 · 딱 적당 {(v == 0).mean() * 100:5.1f}% · "
                    f"{lo_w} {(v < 0).mean() * 100:5.1f}% · {hi_w} {(v > 0).mean() * 100:5.1f}%")
        if not any(a in train.columns for a in TASTE_AXES):
            say("  (JAR 라벨 없음: 짠맛만 “싱겁다” 비율로 계산)")

        if args.learn:
            lw = learn_weights(rec, rv, ingr, args, exclude_users=test["user_id"].unique())
            if lw:
                R.lw = load_weights()
                weights_report(lw, say)

        # 벡터가 말이 되는지: 재료 이웃
        say("\n── 재료 벡터 확인 (가장 가까운 재료) ──")
        for w in ["soy_sauce", "curry_powder", "salt", "peanut_butter", "basil", "lemon_juice"]:
            if w in w_ing.wv:
                nb = ", ".join(f"{a}({s:.2f})" for a, s in w_ing.wv.most_similar(w, topn=6))
                say(f"  {w:<14} → {nb}")

        log("[5/5] 평가 (leave-last-out)...")
        ev = evaluate(R, train, test, args.neg, args.seed, k=10)
        ev.to_csv("out/w2v_eval.csv", index=False, encoding="utf-8-sig")
        say(f"\n── 평가: 마지막 고평가 레시피 1개 + 오답 {args.neg}개 중 상위 10 안에 드나 ──")
        say("  균등 = 오답을 균등하게 뽑음 (리뷰 1~2건짜리 오답이 대부분 → 인기순이 유리)")
        say("  인기 = 오답을 리뷰 수에 비례해 뽑음 (인기 레시피끼리 겨룸 → 취향을 맞혔는지)")
        say(f"{'방법':<12}{'균등 Hit':>10}{'균등 NDCG':>11}{'인기 Hit':>10}{'인기 NDCG':>11}"
            f"   (무작위 기대 Hit@10 = {10 / (args.neg + 1):.2f})")
        names = {"random": "무작위", "popular": "인기순", "rating": "별점순", "ingr": "재료벡터",
                 "item": "행동벡터", "hybrid": "혼합", "hybrid+pop": "혼합+인기", "final": "최종(취향+인기)", "learned": "학습 가중치"}
        for _, r in ev.iterrows():
            say(f"{names[r.method]:<12}{r['hit@10_uniform']:>10.3f}{r['ndcg@10_uniform']:>11.3f}"
                f"{r['hit@10_pop']:>10.3f}{r['ndcg@10_pop']:>11.3f}")
        say(f"(평가 사용자 {int(ev['n'].iloc[0]):,}명 · 혼합 = 행동 {args.w_item:.0%} + 재료 {1 - args.w_item:.0%})")

        # 비슷한 레시피 예시
        say("\n── 비슷한 레시피 예시 (혼합 벡터) ──")
        ex = rec[(rec["n_reviews"] >= 50) & rec["name"].str.contains("curry", case=False)].head(1)
        for rid in ex["id"]:
            say(f"기준: {rec.set_index('id').at[rid, 'name']} (id {rid})")
            for _, r in R.similar(rid, 8).iterrows():
                say(f"  {r.cos:5.2f}  {r['name']}  (리뷰 {r.n_reviews})")

    # ── 데모 추천 ──
    if args.history:
        hist = parse_history(args.history)
        who = "직접 입력한 히스토리"
    else:
        uid = args.user
        if uid is None:
            pos = train[train["rating"] >= POS_RATING].groupby("user_id").size()
            uid = int(pos[(pos >= 8) & (pos <= 40)].sample(1, random_state=args.seed).index[0])
        d = train[train["user_id"] == uid]
        hist = list(zip(d["recipe_id"], d["rating"]))
        who = f"사용자 {uid}"
    avoid = [a.strip() for a in args.avoid.split(",") if a.strip()]
    # 고른 식이 제약에 기본값(한 끼 권장량)을 채우고, 사용자가 직접 준 값이 있으면 그걸 쓴다
    diets = {DIET_KEY.get(d.strip().lower(), DIET_KEY.get(d.strip())) for d in args.diet.split(",") if d.strip()}
    diets.discard(None)
    if "sodium_mg" in diets and args.sodium_max is None:
        args.sodium_max = MEAL_DEFAULT["sodium_mg"]
    if "sugar_g" in diets and args.sugar_max is None:
        args.sugar_max = MEAL_DEFAULT["sugar_g"]
    if "kcal" in diets and args.kcal_max is None:
        args.kcal_max = MEAL_DEFAULT["kcal"]
    filt = dict(query=args.query, sodium_max=args.sodium_max, kcal_max=args.kcal_max,
                sugar_max=args.sugar_max, avoid=avoid, tag=args.tag)
    axes = [a for k in ("sodium_mg", "sugar_g", "kcal") if k in diets for a in DIET_AXES[k]] or None

    say("\n" + "═" * 78)
    say(f"데모 추천 · {who}")
    say("═" * 78)
    say("히스토리 (최근 10개):")
    name_of = rec.set_index("id")["name"]
    for rid, r in hist[-10:]:
        say(f"  {'★' * int(r) if r > 0 else '(별점 없음)':<6} {name_of.get(rid, rid)}")
    cond = [f"검색 '{args.query}'"] if args.query else []
    if args.tag: cond.append(f"종류 {args.tag}")
    if args.sodium_max is not None: cond.append(f"나트륨 ≤ {args.sodium_max:.0f}mg")
    if args.kcal_max is not None: cond.append(f"칼로리 ≤ {args.kcal_max:.0f}")
    if args.sugar_max is not None: cond.append(f"당 ≤ {args.sugar_max:.0f}g")
    if avoid: cond.append("피할 재료 " + "·".join(avoid))
    say("조건: " + " · ".join(cond) + f" · 리뷰 {args.min_reviews}건 이상")
    n_c = len(R.candidates(**filt))
    say(f"조건 통과 후보 {n_c:,}개")

    pc = lambda v: "-" if pd.isna(v) else f"{v * 100:.0f}%"
    main_ax = (axes or ["salty"])[0]
    ko, lo_w, hi_w = TASTE_AXES[main_ax]
    # 표시용 맛 만족도: 빌려 온 값으로 다시 계산 (평가에는 쓰지 않음)
    USE_SMOOTHED[0] = True
    R.rec = recipe_stats(R.rec, rv)
    sm_note = "재료 이웃에서 빌려 온 값" if os.path.exists("out/taste_smoothed.csv") else "자기 리뷰만 (17단계를 돌리면 이웃 보정)"
    say(f"순위: 취향(행동 {int(FINAL_W_ITEM * 100)}%) + λ{FINAL_CFG['lam']} × 인기도 · 맛 만족도는 표시용"
        f" ({', '.join(TASTE_AXES[a][0] for a in (axes or list(TASTE_AXES)))} · {sm_note})")

    # 맛 변화 예측 (14단계) · 대체 재료 (15단계)
    risk, mod = None, None
    for dk in ("sugar_g", "kcal", "sodium_mg"):
        if dk in diets:
            mod = DIET_MOD[dk]
            break
    if mod and os.path.exists("out/taste_change_risk.csv"):
        rk = pd.read_csv("out/taste_change_risk.csv")
        risk = rk[rk["바꾼 것"] == mod].set_index("recipe_id")
    subs = None
    if os.path.exists("out/substitute_pairs.csv"):
        sp_ = pd.read_csv("out/substitute_pairs.csv")
        subs = sp_[(sp_["사례수"] >= 5) & (sp_["성공률"] >= 0.8)].sort_values("신뢰하한", ascending=False)
    sub_items = [i for dk in ("sugar_g", "kcal", "sodium_mg") if dk in diets for i in DIET_SUB_ITEMS[dk]]
    ing_of = R.rec.set_index("id")["ing_list"]

    def sub_hint(rid):
        if subs is None:
            return ""
        have = {t.replace("_", " ") for t in ing_of.get(rid, [])}
        for it in sub_items:
            if it in have:
                c = subs[subs["sub_from"] == it]
                if avoid:
                    c = c[[not any(re.search(ALLERGENS.get(ALLERGEN_ALIAS.get(a, a), rf"\b{re.escape(a)}"), t, re.I)
                                   for a in avoid) for t in c["sub_to"]]]
                if len(c):
                    r0 = c.iloc[0]
                    return f"{it} → {r0['sub_to']} (성공 {r0['성공률']:.2f}, {int(r0['사례수'])}건)"
        return ""

    res = R.recommend(hist, k=args.k, min_reviews=args.min_reviews, axes=axes, **filt)
    # 비교 기준: 같은 맛 축의 전체 레시피 평균 (리뷰어는 문제 있을 때만 맛을 언급해서 '딱 적당' 비율은 원래 낮음)
    tv = R.taste(axes)
    t_avg = float(np.nanmean(tv[R.pop >= args.min_reviews]))
    rel = lambda v: "-" if pd.isna(v) or t_avg <= 0 else f"{v / t_avg:.1f}배"
    if res.empty:
        say("  조건을 만족하는 레시피가 없습니다. 조건을 완화해 보세요.")
    else:
        say(f"\n{'순위':<4}{'나트륨':>8}{'당':>6}{'kcal':>6}{'별점':>6}{'리뷰':>6}{'맛적당':>7}{'평균대비':>7}"
            f"{'바꾸면 적당':>11}  레시피  ← 비슷한 기록")
        for i, r in res.iterrows():
            pr_ok = "-" if risk is None or r["id"] not in risk.index else f"{risk.at[r['id'], 'p_적당'] * 100:.0f}%"
            say(f"{i + 1:<4}{r.sodium_mg:>6.0f}mg{r.sugar_g:>5.0f}g{r.calories:>6.0f}{r.rating_bayes:>6.2f}{int(r.n_reviews):>6}"
                f"{pc(r.taste):>7}{rel(r.taste):>9}{pr_ok:>11}  {r['name']}  ← {r.get('because', '')}")
            h = sub_hint(r["id"])
            if h:
                say(f"{'':<10}대체 제안: {h}")
        say(f"  맛적당 = 고른 제약의 맛 축에서 '딱 적당' 비율 (전체 평균 {t_avg * 100:.0f}% · 평균대비 1.0배 초과면 평균보다 적당)"
            f"\n    ※ 리뷰는 맛이 과하거나 부족할 때 주로 언급돼서 '딱 적당' 비율은 원래 낮게 나옴 → 절대값보다 평균대비로 볼 것")
        say(f"  바꾸면 적당 = {mod or '-'} 시 맛이 적당할 확률 (14단계, 라벨 3건 이상 레시피)")

    # 비교: 개인화 없이 같은 조건
    base = R.recommend([], k=5, min_reviews=args.min_reviews, axes=axes, **filt)
    if not base.empty:
        say("\n(비교) 히스토리 없이 같은 조건 상위 5: " + " / ".join(base["name"]))

    say(f"\n소요 {time.time() - T0:.0f}초")
    fn = "out/w2v_eval.txt" if not args.load else "out/w2v_demo.txt"
    with open(fn, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"\n→ {fn}")


if __name__ == "__main__":
    main()