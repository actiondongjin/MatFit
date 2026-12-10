"""
14단계: 맛 변화 예측 — 레시피를 식이 제약에 맞게 바꾸면 맛이 어떻게 변할까

리뷰 중에는 "소금을 줄였다 / 설탕을 반만 넣었다 / 저지방 치즈를 썼다"처럼
레시피를 바꾼 뒤 결과까지 적은 것이 있다. 그 결과를 같은 리뷰의 JAR 점수로 읽는다.

  바꾼 것         결과를 읽는 맛 축      부족(−)        적당(0)     과함(+)
  소금 줄임        짠맛 (salty)          싱겁다         딱 적당      여전히 짜다
  설탕 줄임        단맛 (sweet)          덜 달다        딱 적당      여전히 달다
  지방 줄임        촉촉함 (dryness)       질척하다       딱 적당      퍽퍽하다

맛은 한쪽으로만 변하지 않는다. 소금을 줄였어도 간장 · 치즈 때문에 여전히 짤 수 있다.
그래서 정답을 세 갈래(부족 / 적당 / 과함)로 두고 예측한다.

입력 (레시피 특징)
  · 바꾼 영양소의 1인분 %DV, 칼로리, 재료 수
  · 그 레시피의 원래 맛 강도: 다른 리뷰들의 같은 축 JAR 평균 · 부족 비율 · 과함 비율
  · 자주 나오는 재료가 들어 있는가 (재료별로 결과에 미치는 방향을 해석할 수 있게)
    재료 이름은 ing_canon.py 로 통일 (eggs / egg / large eggs → egg 등, 끄려면 --no-canon)
웹용 레시피별 확률: 랜덤 포레스트 (22_taste_models.py 비교 결과), 화면 확률은 실제 비율로 보정
  · 재료 벡터 요약 (13단계 out/recipe_vecs.npz 가 있으면)
출력
  · 레시피를 바꿨을 때 부족 / 적당 / 과함 확률
평가
  · 레시피 단위 5겹 교차검증 (같은 레시피가 학습 · 평가에 동시에 들어가지 않게)
  · 비교: 다수 클래스 · 원래 맛 강도만 쓴 모델

입력 파일
  data/RAW_recipes.csv
  out/labeled_rule.csv       (02_label.py --mode rule 결과: 리뷰 텍스트 + JAR 점수)
  out/recipe_vecs.npz        (선택, 13_w2v_recommend.py 결과)
출력 파일
  out/taste_change.txt          ★ 요약 (이 파일을 보내주면 됨)
  out/taste_change_eval.csv     바꾼 종류별 · 모델별 성능
  out/taste_change_coef.csv     재료 · 특징이 부족 / 과함 쪽으로 미는 정도
  out/taste_change_risk.csv     레시피별 예측 (바꿨을 때 부족 / 적당 / 과함 확률)
  out/fig_taste_change.png      바꾼 종류별 결과 분포

실행
  python 14_taste_change.py
"""

import argparse
import ast
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config as C
from ing_canon import canon

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="This pattern is interpreted")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("out", exist_ok=True)
T0 = time.time()


def log(msg):
    m, s = divmod(int(time.time() - T0), 60)
    print(f"[{m:02d}:{s:02d}] {msg}", flush=True)


NUTRITION_COLS = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv",
                  "protein_pdv", "satfat_pdv", "carbs_pdv"]

# ── 리뷰 속 수정 표현 (12_target_check.py 와 같은 정의 + 지방) ──────────
SALT_MOD = (r"\b(?:(?:used |use |added |add )?(?:less|reduced|half the|halved the|no added|no extra)\s+salt|"
            r"(?:cut(?: back| down)?(?: on)?|omitted|omit|left out|skipped|eliminated|reduced)\s+(?:the |all |some )?salt|"
            r"low[- ]sodium (?:soy|broth|stock|bouillon|beans|tomato\w*|chicken|cheese)|"
            r"salt substitute|no[- ]salt (?:seasoning|added)|mrs\.? dash)\b")
SUGAR_MOD = (r"\b(?:(?:used |use |added |add )?(?:less|reduced|half the|halved the)\s+sugar|"
             r"(?:cut(?: back| down)?(?: on)?|omitted|omit|left out|skipped|reduced)\s+(?:the |all |some )?sugar|"
             r"splenda|stevia|sugar substitute|sugar[- ]free (?:syrup|jello|pudding|chocolate))\b")
FAT_MOD = (r"\b(?:(?:used |use )?(?:less|reduced|half the|halved the)\s+(?:butter|oil|fat|cream|cheese|mayo\w*)|"
           r"(?:cut(?: back| down)?(?: on)?|omitted|left out|skipped|reduced)\s+(?:the |some )?(?:butter|oil|fat)|"
           r"(?:low|reduced)[- ]fat (?:milk|cheese|sour cream|yogurt|cream cheese|mayo\w*|cheddar|mozzarella)|"
           r"fat[- ]free (?:milk|cheese|sour cream|yogurt|half and half|cream cheese|cheddar)|"
           r"light (?:sour cream|cream cheese|mayo\w*)|skim milk|"
           r"applesauce (?:instead of|for|in place of) (?:the )?(?:oil|butter))\b")

MODS = {   # 이름: (정규식, 결과를 읽는 축, 바꾼 영양소, 한글, 부족, 과함)
    "salt_down": (SALT_MOD, "salty", "sodium_pdv", "소금 줄임", "싱겁다", "여전히 짜다"),
    "sugar_down": (SUGAR_MOD, "sweet", "sugar_pdv", "설탕 줄임", "덜 달다", "여전히 달다"),
    "fat_down": (FAT_MOD, "dryness", "fat_pdv", "지방 줄임", "질척하다", "퍽퍽하다"),
}
CLASSES = np.array([-1, 0, 1])          # 부족 · 적당 · 과함

# ── 리뷰 속 '어떻게 바꿨나' 특징 (25단계 입력에 추가) ─────────────────────
#   정답(y)은 바꾼 표현 '뒤' 문장의 맛 단어로 만든다. 여기서는 맛 단어를 쓰지 않고 ("half as sweet" 같은 결과 표현도 안 잡게)
#   '얼마나 · 무엇으로 · 같이 무엇을' 바꿨는지만 읽는다 (서비스에서 사용자가 고르는 정보).
SUBST = {
    "salt_down": r"low[- ]sodium|reduced[- ]sodium|salt substitute|mrs\.? dash|no[- ]salt|unsalted|salt[- ]free",
    "sugar_down": r"splenda|stevia|truvia|sweetener|sugar[- ]free|sugar substitute",
    "fat_down": r"low[- ]fat|fat[- ]free|reduced[- ]fat|non[- ]?fat|light (?:sour cream|cream cheese|mayo\w*|butter)|skim|"
                r"applesauce|greek yogurt|egg whites?|cooking spray|olive oil spray",
}
NATURAL_SWEET = r"\b(?:honey|maple syrup|agave|applesauce|mashed banana|dates)\b"
DETAIL_RX = [
    ("바꾼 방법:절반", r"\b(?:half(?!\s+as\b)|halved|1/2|50 ?%)\b"),
    ("바꾼 방법:1/3~3/4", r"\b(?:1/3|1/4|3/4|2/3|a third|a quarter|third of|quarter of)\b"),
    ("바꾼 방법:아예 뺌", r"\b(?:omit\w*|left (?:it )?out|leave (?:it )?out|skip\w*|eliminat\w*|without (?:the |any )?(?:salt|sugar|butter|oil)|"
                     r"no (?:salt|sugar|butter|oil)\b)"),
    ("바꾼 방법:조금만", r"\b(?:(?:a (?:little|bit|tad)|slightly) less (?:salt|sugar|butter|oil|fat|cheese)|cut back a (?:little|bit))\b"),
    ("바꾼 방법:맛 보완 재료 추가", r"\b(?:add(?:ed)?|threw in|used) (?:some |extra |more |a little |a bit of |a dash of |a squeeze of )?"
                          r"(?:fresh )?(?:garlic|lemon|lime|herbs?|spices?|pepper|vinegar|cinnamon|vanilla|onion|cumin|chili|"
                          r"chilli|paprika|ginger|nutmeg|soy sauce|worcestershire)\b"),
]


# ── '다음엔 줄이겠다'(가정 · 미래형)는 실제로 바꾼 게 아니다 ───────────────
#   "I will cut down on the salt next time, it was a little salty" → 원래 레시피가 짰다는 뜻이지 줄인 결과가 아님
#   줄인 표현 바로 앞(같은 문장 40자 안)이나 바로 뒤(20자 안)에 미래 · 가정 표현이 있으면 그 표현은 건너뜀
HYPO_BEFORE = (r"\b(?:next\s+time|will|i'?ll|would|i'?d|might|may|should|could|probably|plan(?:ning)?\s+to|going\s+to|gonna|"
               r"if\s+(?:you|i)|you\s+(?:can|could|may|might)|consider|recommend|suggest|maybe|perhaps|try\s+(?:to|using))\b")
HYPO_AFTER = r"\b(?:next\s+time|in\s+the\s+future|the\s+next\s+time)\b"


CONCESSIVE = r"\b(?:even\s+though|even\s+tho|although|though|despite|in\s+spite\s+of|even\s+with|even\s+after|even\s+when|even\s+if)\b"


def first_real(t, rx):
    """실제로 바꾼 첫 번째 수정 표현 (미래형 · 가정이면 건너뜀). 없으면 None."""
    for m in re.finditer(rx, t):
        pre = re.split(r"[.!?;]", t[max(0, m.start() - 40):m.start()])[-1]
        post = re.split(r"[.!?;]", t[m.end():m.end() + 20])[0]
        if re.search(HYPO_BEFORE, pre) or re.search(HYPO_AFTER, post):
            continue
        return m
    return None


def author_feats(lab, allv, axis, d, lo_w, hi_w, m=5):
    """리뷰 쓴 사람의 입맛: 그 사람이 '다른' 리뷰들에서 이 맛 축에 준 평가 (자기 리뷰는 뺌).
    리뷰가 적으면 전체 평균 쪽으로 당김 (m = 5건 분량). 정답(바꾼 표현 뒤 문장)은 쓰지 않음."""
    ga = allv.groupby("user_id")[axis]
    u_sum, u_n = ga.sum(), ga.size()
    u_lo = (allv[axis] < 0).groupby(allv["user_id"]).sum()
    u_hi = (allv[axis] > 0).groupby(allv["user_id"]).sum()
    mu, p_lo, p_hi = allv[axis].mean(), (allv[axis] < 0).mean(), (allv[axis] > 0).mean()
    rated = lab[lab["rating"] > 0]
    r_sum, r_n = rated.groupby("user_id")["rating"].sum(), rated.groupby("user_id").size()
    a_n = lab.groupby("user_id").size()
    r_mu = rated["rating"].mean()
    u = d["user_id"].to_numpy()
    own = d["orig"].to_numpy(dtype=float); has = ~np.isnan(own); o = np.nan_to_num(own)
    n = u_n.reindex(u).fillna(0).to_numpy() - has
    sm = u_sum.reindex(u).fillna(0).to_numpy() - o
    lo = u_lo.reindex(u).fillna(0).to_numpy() - (has & (o < 0))
    hi = u_hi.reindex(u).fillna(0).to_numpy() - (has & (o > 0))
    own_r = d["rating"].to_numpy(dtype=float); hr = own_r > 0
    rn = r_n.reindex(u).fillna(0).to_numpy() - hr
    rs = r_sum.reindex(u).fillna(0).to_numpy() - np.where(hr, own_r, 0)
    an = a_n.reindex(u).fillna(1).to_numpy() - 1
    n = np.maximum(n, 0)
    UX = np.c_[(sm + mu * m) / (n + m), (lo + p_lo * m) / (n + m), (hi + p_hi * m) / (n + m), np.log1p(n),
               np.log1p(np.maximum(an, 0)), (rs + r_mu * m) / (np.maximum(rn, 0) + m)]
    names = ["작성자: 이 맛 평균 점수", f"작성자: '{lo_w}' 비율", f"작성자: '{hi_w}' 비율", "작성자: 이 맛 리뷰 수(log)",
             "작성자: 전체 리뷰 수(log)", "작성자: 평균 별점"]
    return UX, names, ((n >= 1).mean(), (n >= 5).mean(), float(np.median(n)))


def mod_detail(t, mod):
    """리뷰 한 건에서 '어떻게 바꿨나'를 0/1 로 읽는다. 맛 결과 단어는 쓰지 않음."""
    v = [float(bool(re.search(r, t))) for _, r in DETAIL_RX]
    v.append(float(bool(re.search(rf"\b(?:{SUBST[mod]})\b", t))))
    v.append(float(mod == "sugar_down" and bool(re.search(NATURAL_SWEET, t))))
    others = [m for m in MODS if m != mod]
    v.append(float(any(re.search(MODS[m][0], t) for m in others)))        # 다른 영양소도 같이 줄였나
    v.append(float(len(re.findall(MODS[mod][0], t)) >= 2))                # 같은 영양소를 두 군데 이상 바꿨나
    return v


DETAIL_NAMES = [n for n, _ in DETAIL_RX] + ["바꾼 방법:대체재 사용", "바꾼 방법:꿀·메이플 등 천연 당",
                                           "바꾼 방법:다른 영양소도 줄임", "바꾼 방법:여러 군데 줄임"]
# 웹에 쓰는 예측 모델: 랜덤 포레스트 (22_taste_models.py 비교에서 세 경우 평균 1위 · 화면 확률 보정(ECE)도 트리 중 가장 좋음)
# 값은 22단계에서 가장 많이 고른 조합 (트리 깊이 12 · 잎 최소 표본 20 · 트리 300개)
RF_HP = dict(n_estimators=300, max_depth=12, min_samples_leaf=20)

# 결과를 읽을 때 '바꾼 표현' 자체는 지운다.
# 02_label 규칙에는 "cut the salt" → 짠맛 +2(짜서 줄였다) 같은 규칙이 있어서,
# 지우지 않으면 "소금을 줄였다"는 말 자체가 "짜다"로 읽혀 정답이 오염된다.
NOUN = {"salty": r"salt|saltiness|sodium", "sweet": r"sweetness|sugar", "dryness": r"butter|oil|fat"}


# 수정 리뷰에서 맛 축 표현이 없을 때 결과를 읽는 보조 표현
#   "아무도 몰랐다 · 여전히 맛있었다" → 바꿔도 괜찮았다(0)
#   짠맛: "싱거웠다(bland)" → 부족(−1)
OK_AFTER = (r"\b(?:(?:did\s*n[o']?t|never)\s+miss(?:ed)?\s+(?:it|the)|(?:no\s*one|nobody)\s+(?:noticed|could\s+tell|knew)|"
            r"could\s*n[o']?t\s+tell|(?:still|and\s+it\s+was|it\s+was|tasted)\s+(?:great|perfect|delicious|wonderful|fine|good)|"
            r"plenty\s+of\s+flavou?r|enough\s+flavou?r|perfectly\s+seasoned|just\s+as\s+good)\b")
BLAND = (r"\b(?:bland|tasteless|flavou?rless|lack(?:ed|ing|s)?\s+(?:in\s+)?flavou?r|under-?seasoned)\b")
BLAND_NEG = r"\b(?:not|never|wasn'?t|isn'?t|far\s+from)\s+(?:\w+\s+){0,2}(?:bland|tasteless|flavou?rless)\b"


def read_outcome(t, axis):
    v = C.score_review(t, axis)
    if v is not None:
        return v
    if axis == "salty" and re.search(BLAND, t) and not re.search(BLAND_NEG, t):
        return -1
    if axis == "dryness" and re.search(r"\b(?:was|were|came\s+out|turned\s+out|a\s+bit|a\s+little|kind\s+of|somewhat)\s+(?:dry|rubbery|tough)\b", t):
        return 1
    if re.search(OK_AFTER, t):
        return 0
    return None


def mask_mod(t, rx, axis):
    t = re.sub(rx, " ", t)
    return re.sub(rf"\b(?:cut|cut\s+back|reduce[d]?|halve[d]?|tone[d]?\s+down)(?:\s+on)?\s+(?:the\s+)?(?:{NOUN[axis]})\b",
                  " ", t)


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


# ── 다항 로지스틱 회귀 (부족 / 적당 / 과함) ───────────────────────────
def fit_softmax(X, y, l2=1.0):
    """세 클래스를 같은 비중으로 본다 (대부분 '적당'이라서)."""
    n, d = X.shape
    K = len(CLASSES)
    Y = (y[:, None] == CLASSES[None, :]).astype(float)
    cw = 1.0 / np.maximum(Y.mean(0), 1e-6) / K
    sw = (Y * cw).sum(1)

    def f(w):
        W = w.reshape(d + 1, K)
        Z = X @ W[1:] + W[0]
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        loss = -(sw * np.log((P * Y).sum(1) + 1e-12)).sum() / n + 0.5 * l2 / n * (W[1:] ** 2).sum()
        G = (P - Y) * sw[:, None] / n
        gW = np.vstack([G.sum(0), X.T @ G + l2 / n * W[1:]])
        return loss, gW.ravel()

    r = minimize(f, np.zeros((d + 1) * K), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return r.x.reshape(d + 1, K)


def predict_proba(W, X):
    Z = X @ W[1:] + W[0]
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def macro_f1(y, p):
    fs = []
    for c in CLASSES:
        tp = ((p == c) & (y == c)).sum()
        fp = ((p == c) & (y != c)).sum()
        fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        fs.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.mean(fs)), fs


def auc(score, y):
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def group_folds(groups, k, seed):
    u = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    fold_of = {g: i % k for i, g in enumerate(u)}
    return np.array([fold_of[g] for g in groups])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/labeled_rule.csv")
    ap.add_argument("--top-ing", type=int, default=40, help="재료 특징으로 쓸 자주 나오는 재료 수")
    ap.add_argument("--min-ing", type=int, default=15, help="재료 특징 최소 등장 레시피 수")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-canon", action="store_true", help="재료 이름 통일을 끔 (비교용)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(str(s))

    if not os.path.exists(args.input):
        raise SystemExit(f"{args.input} 이 없습니다. python 01_filter.py → python 02_label.py --mode rule 을 먼저 돌리세요.")

    log("[1/4] 데이터 로딩")
    lab = pd.read_csv(args.input)
    need = {"recipe_id", "review", "rating"} | {m[1] for m in MODS.values()}
    miss = need - set(lab.columns)
    if miss:
        raise SystemExit(f"{args.input} 에 {miss} 컬럼이 없습니다. 02_label.py 를 다시 돌리세요.")
    rec = pd.read_csv("data/RAW_recipes.csv", usecols=["id", "name", "nutrition", "ingredients"])
    rec = parse_nutrition(rec)
    rec["ing_raw"] = rec["ingredients"].apply(lambda s: [x.strip().lower() for x in parse_list(s)])
    rec["n_ing"] = rec["ing_raw"].str.len()
    if args.no_canon:
        rec["ing_list"] = rec["ing_raw"]
    else:
        # 재료 이름 통일 (eggs / egg / large eggs → egg 등, ing_canon.py)
        rec["ing_list"] = rec["ing_raw"].apply(lambda L: list(dict.fromkeys(canon(x) for x in L)))
        raw_cnt = pd.Series([t for L in rec["ing_raw"] for t in set(L)]).value_counts()
        mp = pd.DataFrame({"원래 이름": raw_cnt.index, "레시피 수": raw_cnt.to_numpy()})
        mp["통일 이름"] = mp["원래 이름"].map(canon)
        mp = mp[mp["레시피 수"] >= 15]
        mp.to_csv("out/ingredient_canon.csv", index=False, encoding="utf-8-sig")
        merged = mp[mp["원래 이름"] != mp["통일 이름"]]
        log(f"   재료 이름 통일: 15개 이상 레시피에 나오는 이름 {len(mp):,}개 중 {len(merged):,}개를 합침 "
            f"→ {mp['통일 이름'].nunique():,}개 (out/ingredient_canon.csv)")
    rec = rec.set_index("id")

    vec = None
    if os.path.exists("out/recipe_vecs.npz"):
        z = np.load("out/recipe_vecs.npz")
        M = z["ingr"] - z["ingr"].mean(0)
        _, _, Vt = np.linalg.svd(M[np.random.default_rng(0).choice(len(M), min(20000, len(M)), replace=False)],
                                 full_matrices=False)
        vec = pd.DataFrame(z["ingr"] @ Vt[:8].T, index=z["ids"], columns=[f"재료벡터{i + 1}" for i in range(8)])
        log("   재료 벡터 요약 8차원 사용 (out/recipe_vecs.npz)")

    text = lab["review"].fillna("").astype(str).str.lower()
    lab = lab[lab["recipe_id"].isin(rec.index)].copy()
    text = text.loc[lab.index]

    say("═" * 78)
    say("맛 변화 예측 — 레시피를 바꾸면 맛이 어떻게 변하나")
    say("═" * 78)
    say(f"JAR 라벨 리뷰 {len(lab):,}건 · 레시피 {lab['recipe_id'].nunique():,}개")

    eval_rows, coef_rows, risk_parts = [], [], []
    dist_for_fig = {}
    for mod, (rx, axis, nutr, ko, lo_w, hi_w) in MODS.items():
        log(f"[2/4] {ko}: 수정 리뷰 찾기")
        has_rx = text.str.contains(rx, regex=True)
        is_mod = has_rx.copy()
        is_mod[has_rx] = text[has_rx].apply(lambda t: first_real(t, rx) is not None)
        n_mod = int(is_mod.sum())
        log(f"   미래형 · 가정('다음엔 줄이겠다') 제외: {int(has_rx.sum() - n_mod):,}건 → 실제 수정 리뷰 {n_mod:,}건")
        n_old = int((is_mod & lab[axis].notna()).sum())
        # 바꾼 표현을 지운 문장으로 결과를 다시 읽는다
        masked = text[is_mod].apply(lambda t: mask_mod(t, rx, axis))
        rescored = masked.apply(lambda t: read_outcome(t, axis))
        d = lab.loc[rescored.index].copy()
        d["orig"] = d[axis]
        d[axis] = rescored
        d = d[d[axis].notna()]
        say(f"\n── {ko} ─────────────────────────────────────────────")
        say(f"  수정 리뷰 {n_mod:,}건 · 그중 {TASTE_KO[axis]} 결과까지 적힌 리뷰 {len(d):,}건"
            f"  (바꾼 표현을 지우고 다시 읽음, 지우기 전 {n_old:,}건)")
        if len(d) < 60:
            say("  표본이 적어 모델을 건너뜀 (60건 미만)")
            continue
        d["y"] = np.sign(d[axis]).astype(int)
        dist = d["y"].value_counts(normalize=True).reindex(CLASSES).fillna(0)
        dist_for_fig[ko] = (dist.values, lo_w, hi_w)
        say(f"  결과 분포   {lo_w} {dist[-1] * 100:5.1f}% · 딱 적당 {dist[0] * 100:5.1f}% · {hi_w} {dist[1] * 100:5.1f}%")
        other = lab.loc[~is_mod & lab[axis].notna()]
        r_mod = d.loc[d["rating"] > 0, "rating"].mean()
        say(f"  평균 별점   수정 리뷰 {r_mod:.2f} · 결과가 적당 {d.loc[(d.y == 0) & (d.rating > 0), 'rating'].mean():.2f}"
            f" · {lo_w} {d.loc[(d.y == -1) & (d.rating > 0), 'rating'].mean():.2f}"
            f" · {hi_w} {d.loc[(d.y == 1) & (d.rating > 0), 'rating'].mean():.2f}")

        # ── 특징 ──
        log(f"[3/4] {ko}: 특징 만들기")
        allv = lab.dropna(subset=[axis])
        g = allv.groupby("recipe_id")[axis]
        s_sum, s_n = g.sum(), g.size()
        s_lo = (allv[axis] < 0).groupby(allv["recipe_id"]).sum()
        s_hi = (allv[axis] > 0).groupby(allv["recipe_id"]).sum()
        mu = allv[axis].mean()
        p_lo, p_hi = (allv[axis] < 0).mean(), (allv[axis] > 0).mean()
        m = 5

        def baseline(rids, own=None):
            """그 레시피의 다른 리뷰들이 느낀 맛 강도 (자기 리뷰는 빼고, 적으면 전체 평균 쪽으로)."""
            n = s_n.reindex(rids).fillna(0).to_numpy()
            sm = s_sum.reindex(rids).fillna(0).to_numpy()
            lo = s_lo.reindex(rids).fillna(0).to_numpy()
            hi = s_hi.reindex(rids).fillna(0).to_numpy()
            if own is not None:
                has = ~np.isnan(own)
                o = np.nan_to_num(own)
                n, sm = n - has, sm - o
                lo, hi = lo - (has & (o < 0)), hi - (has & (o > 0))
            return np.c_[(sm + mu * m) / (n + m), (lo + p_lo * m) / (n + m), (hi + p_hi * m) / (n + m),
                         np.log1p(np.maximum(n, 0))]

        cnt = pd.Series([t for L in rec.loc[d["recipe_id"].unique(), "ing_list"] for t in set(L)]).value_counts()
        ings = [t for t in cnt.index if cnt[t] >= args.min_ing and t not in {"salt", "sugar", "water"}][:args.top_ing]

        def feats(rids, own=None):
            r = rec.loc[rids]
            base = baseline(rids, own)
            num = np.c_[r[nutr].clip(0, 500).to_numpy(), r["calories"].clip(0, 3000).to_numpy(), r["n_ing"].to_numpy()]
            ing = np.array([[t in set(L) for t in ings] for L in r["ing_list"]], dtype=float).reshape(len(rids), len(ings))
            parts = [base, num, ing]
            names = (["원래 맛 강도", f"원래 {lo_w} 비율", f"원래 {hi_w} 비율", "리뷰 수(log)",
                      f"{nutr.replace('_pdv', '')} %DV", "칼로리", "재료 수"] + [f"재료:{t}" for t in ings])
            if vec is not None:
                vv = vec.reindex(rids).fillna(0).to_numpy()
                parts.append(vv)
                names += list(vec.columns)
            return np.hstack(parts), names

        X, names = feats(d["recipe_id"].to_numpy(), own=d["orig"].to_numpy(dtype=float))
        y = d["y"].to_numpy()
        X = np.nan_to_num(X)
        base_idx = list(range(4))

        # ── 교차검증 ──
        log(f"[4/4] {ko}: 레시피 단위 {args.folds}겹 교차검증")
        folds = group_folds(d["recipe_id"].to_numpy(), args.folds, args.seed)
        preds = {"다수 클래스": np.zeros(len(y), int), "원래 맛 강도만": np.zeros(len(y), int),
                 "전체 특징": np.zeros(len(y), int)}
        maj = CLASSES[np.argmax([(y == c).sum() for c in CLASSES])]
        for f in range(args.folds):
            tr, te = folds != f, folds == f
            if te.sum() == 0 or len(np.unique(y[tr])) < 2:
                continue
            mean, std = X[tr].mean(0), X[tr].std(0)
            std[std == 0] = 1
            Z = (X - mean) / std
            preds["다수 클래스"][te] = maj
            Wb = fit_softmax(Z[tr][:, base_idx], y[tr])
            preds["원래 맛 강도만"][te] = CLASSES[predict_proba(Wb, Z[te][:, base_idx]).argmax(1)]
            Wf = fit_softmax(Z[tr], y[tr])
            preds["전체 특징"][te] = CLASSES[predict_proba(Wf, Z[te]).argmax(1)]
        say(f"  성능 (레시피 단위 {args.folds}겹 교차검증 · 세 갈래 macro-F1, 무작위 ≈ 0.33)")
        for k, p in preds.items():
            mf, fs = macro_f1(y, p)
            acc = (p == y).mean()
            say(f"    {k:<12} macro-F1 {mf:.3f} · 정확도 {acc:.3f} · F1 {lo_w} {fs[0]:.2f} / 적당 {fs[1]:.2f} / {hi_w} {fs[2]:.2f}")
            eval_rows.append({"바꾼 것": ko, "모델": k, "macro_F1": round(mf, 3), "정확도": round(acc, 3),
                              f"F1_부족": round(fs[0], 3), "F1_적당": round(fs[1], 3), "F1_과함": round(fs[2], 3),
                              "표본": len(y)})

        # ── 추가 분석 ①: 특징 묶음 빼 보기 · 이진(적당 vs 아님) AUC · 신뢰구간 ──
        def cv(cols, yy=None, idx=None):
            yy = y if yy is None else yy
            XX = X if idx is None else X[idx]
            fo = folds if idx is None else group_folds(d["recipe_id"].to_numpy()[idx], args.folds, args.seed)
            pr, P = np.zeros(len(yy), int), np.zeros((len(yy), 3))
            for f in range(args.folds):
                tr, te = fo != f, fo == f
                if te.sum() == 0 or len(np.unique(yy[tr])) < 2:
                    continue
                mean_, std_ = XX[tr].mean(0), XX[tr].std(0)
                std_[std_ == 0] = 1
                Zc = (XX[:, cols] - mean_[cols]) / std_[cols]
                W_ = fit_softmax(Zc[tr], yy[tr])
                P[te] = predict_proba(W_, Zc[te])
                pr[te] = CLASSES[P[te].argmax(1)]
            return pr, P

        n_ing = len(ings)
        groups = {"원래 맛 강도": list(range(0, 4)), "영양값": list(range(4, 7)),
                  "재료 포함": list(range(7, 7 + n_ing)), "재료 벡터": list(range(7 + n_ing, X.shape[1]))}
        groups = {k: v for k, v in groups.items() if v}
        allc = list(range(X.shape[1]))
        p_full, P_full = cv(allc)
        mf_full = macro_f1(y, p_full)[0]
        abl = []
        for gname, gcols in groups.items():
            rest = [c for c in allc if c not in gcols]
            mf_wo = macro_f1(y, cv(rest)[0])[0] if rest else float("nan")
            mf_only = macro_f1(y, cv(gcols)[0])[0]
            abl.append(f"{gname}: 빼면 {mf_wo - mf_full:+.3f} / 이것만 {mf_only:.3f}")
            eval_rows.append({"바꾼 것": ko, "모델": f"{gname}만", "macro_F1": round(mf_only, 3), "표본": len(y)})
        say("  특징 묶음 실험 (macro-F1)  " + " · ".join(abl))
        ok = (y != 0).astype(int)
        if 0 < ok.mean() < 1:
            a_bin = auc(1 - P_full[:, 1], ok)
            rng_b = np.random.default_rng(args.seed)
            bs = []
            for _ in range(300):
                ii = rng_b.integers(0, len(y), len(y))
                bs.append(macro_f1(y[ii], p_full[ii])[0])
            say(f"  이진 과제 (적당 vs 변함) AUC {a_bin:.3f} · 세 갈래 macro-F1 {mf_full:.3f} "
                f"[95% {np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
            eval_rows.append({"바꾼 것": ko, "모델": "이진 AUC(적당 vs 변함)", "macro_F1": round(a_bin, 3), "표본": len(y)})

        # ── 추가 분석 ②: 맛 표현이 '바꾼 표현' 앞에 있나(이유) 뒤에 있나(결과) ──
        before_y, after_y = [], []
        for t in text.loc[d.index]:
            mm = first_real(t, rx)
            if not mm:
                before_y.append(None)
                after_y.append(None)
                continue
            before_y.append(read_outcome(mask_mod(t[:mm.start()], rx, axis), axis))
            after_y.append(read_outcome(mask_mod(t[mm.end():], rx, axis), axis))
        bb = pd.Series(before_y, index=d.index)
        aa = pd.Series(after_y, index=d.index)
        only_b = (bb.notna() & aa.isna()).mean()
        only_a = (aa.notna() & bb.isna()).mean()
        both = (aa.notna() & bb.notna()).mean()
        say(f"  맛 표현 위치  바꾼 표현 앞에만(이유일 수 있음) {only_b * 100:.0f}% · 뒤에만(결과) {only_a * 100:.0f}% · 양쪽 {both * 100:.0f}%")
        # 양보 표현이면 앞 문장도 결과: "It was still salty even though I cut the salt" → 앞의 'still salty' 가 결과
        resc = 0
        for k_, t in zip(d.index, text.loc[d.index]):
            if pd.notna(aa.at[k_]):
                continue
            mm = first_real(t, rx)
            if not mm:
                continue
            sent = re.split(r"[.!?;]", t[:mm.start()])[-1]
            m2 = re.search(CONCESSIVE + r"[^,]*$", sent)
            if m2 and m2.start() > 0:
                v = read_outcome(mask_mod(sent[:m2.start()], rx, axis), axis)
                if v is not None:
                    aa.at[k_] = v; resc += 1
        if resc:
            say(f"  양보 표현(even though · although · despite) 앞 결과 살림: {resc:,}건")
        strict = aa.notna().to_numpy()
        if strict.sum() >= 60:
            ys = np.sign(aa[strict].astype(float)).astype(int).to_numpy()
            ds = pd.Series(ys).value_counts(normalize=True).reindex(CLASSES).fillna(0)
            ps, _ = cv(allc, ys, np.flatnonzero(strict))
            mfs = macro_f1(ys, ps)[0]
            say(f"  엄격 기준 (바꾼 표현 뒤 문장만, {strict.sum():,}건)  {lo_w} {ds[-1] * 100:.1f}% · 적당 {ds[0] * 100:.1f}% · "
                f"{hi_w} {ds[1] * 100:.1f}% · macro-F1 {mfs:.3f}")
            eval_rows.append({"바꾼 것": ko, "모델": "엄격 기준(뒤 문장만)", "macro_F1": round(mfs, 3), "표본": int(strict.sum()),
                              "F1_부족": None})
            dist_for_fig[ko + " (엄격)"] = (ds.values, lo_w, hi_w)

        # ── 전체로 다시 학습 → 해석 · 레시피별 예측 ──
        mean, std = X.mean(0), X.std(0)
        std[std == 0] = 1
        W = fit_softmax((X - mean) / std, y)

        # ── 정답 = 바꾼 표현 '뒤' 문장의 맛 (엄격 기준: "짜서 줄였다" 같은 이유를 결과로 세지 않게) ──
        MX = np.array([mod_detail(t, mod) for t in text.loc[d.index]], dtype=float).reshape(len(d), len(DETAIL_NAMES))
        UX, ux_names, ux_cov = author_feats(lab, allv, axis, d, lo_w, hi_w)
        sel = strict if strict.sum() >= 60 else np.ones(len(d), bool)
        if strict.sum() >= 60:
            Xs_, ys_, gs_ = X[strict], np.sign(aa[strict].astype(float)).astype(int).to_numpy(), d["recipe_id"].to_numpy()[strict]
        else:
            Xs_, ys_, gs_ = X, y, d["recipe_id"].to_numpy()
        say("  리뷰 속 바꾼 방법 비율  " + " · ".join(f"{n.split(':')[1]} {v * 100:.0f}%"
                                              for n, v in zip(DETAIL_NAMES, MX[sel].mean(0))))
        # 21 ~ 25단계 (튜닝 · 모델 비교 · 최종)용 학습 데이터 저장
        #   X = 레시피 특징 55개, MX = 리뷰 속 바꾼 방법 9개, rev_idx = labeled_rule.csv 의 행 번호 (예시 표용)
        np.savez(f"out/tc_data_{mod}.npz", X=Xs_, y=ys_, groups=gs_,
                 names=np.array(names), info=np.array([ko, lo_w, hi_w]),
                 MX=MX[sel], mx_names=np.array(DETAIL_NAMES), rev_idx=d.index.to_numpy()[sel],
                 UX=UX[sel], ux_names=np.array(ux_names))
        say(f"  작성자 입맛 특징: 이 축 리뷰가 자기 것 말고 1건 이상인 작성자 {ux_cov[0] * 100:.0f}% · "
            f"5건 이상 {ux_cov[1] * 100:.0f}% · 다른 리뷰 수 중앙값 {ux_cov[2]:.0f}건")
        # 웹에 쓰는 레시피별 확률: 랜덤 포레스트 (22_taste_models.py 비교 결과)
        gbm = None
        try:
            from sklearn.ensemble import RandomForestClassifier
            cw = {c: len(ys_) / (3 * max((ys_ == c).sum(), 1)) for c in CLASSES}
            ms_, ss_ = np.zeros(Xs_.shape[1]), np.ones(Xs_.shape[1])     # 트리는 표준화가 필요 없음
            if len(np.unique(ys_)) == 3:
                gbm = RandomForestClassifier(max_features="sqrt", n_jobs=-1, random_state=0, **RF_HP)
                gbm.fit(np.nan_to_num(Xs_), ys_, sample_weight=np.array([cw[v] for v in ys_]))
                say(f"  웹용 예측 모델: 랜덤 포레스트 (깊이 {RF_HP['max_depth']} · 잎 최소 {RF_HP['min_samples_leaf']} · "
                    f"트리 {RF_HP['n_estimators']}개), 정답 = 바꾼 표현 뒤 문장 {len(ys_):,}건")
        except ImportError:
            say("  scikit-learn 이 없어 웹용 예측은 다항 로지스틱으로 (pip install scikit-learn)")
        eff_lo = W[1:, 0] - W[1:, 1]        # 적당 대비 부족 쪽으로 미는 정도
        eff_hi = W[1:, 2] - W[1:, 1]        # 적당 대비 과함 쪽으로 미는 정도
        for nm, a, b in zip(names, eff_lo, eff_hi):
            coef_rows.append({"바꾼 것": ko, "특징": nm, f"부족 쪽": round(a, 3), "과함 쪽": round(b, 3)})
        ing_eff = [(nm, a, b) for nm, a, b in zip(names, eff_lo, eff_hi) if nm.startswith("재료:")]
        if ing_eff:
            top_lo = sorted(ing_eff, key=lambda t: -t[1])[:5]
            top_hi = sorted(ing_eff, key=lambda t: -t[2])[:5]
            top_ok = sorted(ing_eff, key=lambda t: max(t[1], t[2]))[:5]
            say(f"  {lo_w} 쪽으로 미는 재료  " + ", ".join(f"{n[3:]}({a:+.2f})" for n, a, _ in top_lo))
            say(f"  {hi_w} 쪽으로 미는 재료  " + ", ".join(f"{n[3:]}({b:+.2f})" for n, _, b in top_hi))
            say(f"  맛을 지켜주는 재료     " + ", ".join(f"{n[3:]}" for n, _, _ in top_ok))
        say(f"  원래 맛 강도 효과      {lo_w} 쪽 {eff_lo[0]:+.2f} · {hi_w} 쪽 {eff_hi[0]:+.2f}"
            "  (원래 강할수록 줄여도 과함, 약할수록 부족이 되기 쉬운가)")

        # 레시피별 예측: 그 축 라벨이 3건 이상인 레시피
        rids = s_n[s_n >= 3].index.intersection(rec.index).to_numpy()
        if len(rids):
            Xr, _ = feats(rids)
            if gbm is not None:
                P = gbm.predict_proba((np.nan_to_num(Xr) - ms_) / ss_)
                # 학습 때 적은 클래스에 준 가중치를 되돌려, 화면에 보일 확률을 실제 비율 기준으로 맞춤
                prior = np.array([(ys_ == c).mean() for c in CLASSES])
                P = P * prior
                P = P / P.sum(1, keepdims=True)
            else:
                P = predict_proba(W, (np.nan_to_num(Xr) - mean) / std)
            risk_parts.append(pd.DataFrame({"recipe_id": rids, "name": rec.loc[rids, "name"].to_numpy(),
                                            "바꾼 것": ko, f"p_부족": P[:, 0].round(3), "p_적당": P[:, 1].round(3),
                                            "p_과함": P[:, 2].round(3)}))

    if eval_rows:
        pd.DataFrame(eval_rows).to_csv("out/taste_change_eval.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(coef_rows).to_csv("out/taste_change_coef.csv", index=False, encoding="utf-8-sig")
    if risk_parts:
        risk = pd.concat(risk_parts)
        risk.to_csv("out/taste_change_risk.csv", index=False, encoding="utf-8-sig")
        say(f"\n레시피별 예측 {len(risk):,}행 → out/taste_change_risk.csv (13단계 추천에 연결 가능)")

    if dist_for_fig:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 0.9 + 0.8 * len(dist_for_fig)))
            labels = list(dist_for_fig)
            en = {"소금 줄임": "less salt", "설탕 줄임": "less sugar", "지방 줄임": "less fat",
                  "소금 줄임 (엄격)": "less salt (strict)", "설탕 줄임 (엄격)": "less sugar (strict)",
                  "지방 줄임 (엄격)": "less fat (strict)"}
            for i, k in enumerate(labels):
                v = dist_for_fig[k][0]
                left = 0
                for j, (val, col) in enumerate(zip(v, ["#4B7BB5", "#3F7F6B", "#C0603A"])):
                    ax.barh(i, val, left=left, color=col, label=["too little", "just right", "too much"][j] if i == 0 else None)
                    if val > 0.06:
                        ax.text(left + val / 2, i, f"{val * 100:.0f}%", ha="center", va="center", color="white", fontsize=10)
                    left += val
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels([en.get(k, k) for k in labels])
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xlabel("share of reviews (same review: what was changed → how it tasted)")
            ax.legend(loc="lower right", fontsize=9, ncol=3, bbox_to_anchor=(1, 1.02), frameon=False)
            plt.tight_layout()
            plt.savefig("out/fig_taste_change.png", dpi=150)
            plt.close()
        except Exception as e:
            print("그림 생략:", e)

    say(f"\n소요 {time.time() - T0:.0f}초")
    with open("out/taste_change.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n→ out/taste_change.txt")


TASTE_KO = {"salty": "짠맛", "sweet": "단맛", "dryness": "촉촉함"}

if __name__ == "__main__":
    main()