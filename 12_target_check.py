"""
12단계: 타겟 사용자 방향 검증 (저염 · 저당 · 다이어트 · 알레르기)

멘토링에서 나온 질문 "이 프로젝트가 누구의 어떤 문제를 푸나"에 숫자로 답한다.
타겟마다 네 가지를 본다.

  ① 공급   그 사용자에게 맞는 레시피가 충분히 있나 (영양 기준 · 태그 · 재료)
  ② 수요   그런 사용자가 리뷰에 실제로 등장하나 ("my husband is on a low sodium diet")
  ③ 문제   조건을 지킨 레시피가 정말 맛 불만(싱겁다 · 덜 달다)을 더 받나, 별점이 낮나
  ④ 해결   조건을 지키면서도 불만이 적은 레시피가 있나, 그 레시피에 공통 재료가 있나
            + 리뷰에서 "소금을 줄였다 / 땅콩 대신 ~를 썼다" 같은 수정 사례의 결과

입력
  data/RAW_recipes.csv, data/RAW_interactions.csv     (필수)
  out/labeled_rule.csv                                (있으면 JAR 짠맛·단맛 점수도 함께 봄)

출력
  out/target_check.txt                 ★ 전체 요약 (이 파일을 보내주면 됨)
  out/target_supply.csv                타겟별 레시피 수
  out/target_demand.csv                타겟별 리뷰 언급 수 · 평균 별점
  out/target_by_decile.csv             나트륨·당 10분위별 불만 비율 · 별점
  out/target_ingredients.csv           저염 레시피 중 "덜 싱거운" 레시피에 많은 재료
  out/target_quotes.txt                타겟별 리뷰 예시 (발표 · 문제 정의용)
  out/fig_target_sodium.png            나트륨 10분위 vs 싱겁다 비율 · 별점

실행
  python 12_target_check.py
  python 12_target_check.py --nrows 300000     (메모리가 부족할 때 리뷰 일부만)
"""

import argparse
import ast
import os
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted")
warnings.filterwarnings("ignore", category=UserWarning)

os.makedirs("out", exist_ok=True)

NUTRITION_COLS = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv",
                  "protein_pdv", "satfat_pdv", "carbs_pdv"]

# Food.com 의 %DV 기준값(1인분 기준). 정확한 기준값이 공개돼 있지 않아 옵션으로 둔다.
SODIUM_DV_MG = 2300      # --sodium-dv 로 바꿀 수 있음 (구 기준 2400)
SUGAR_DV_G = 50

MIN_REVIEWS = 5          # 레시피 단위 비율을 낼 때 최소 리뷰 수

# ── 리뷰에서 타겟 사용자를 찾는 표현 ─────────────────────────────
DEMAND = {
    "저염": r"\b(?:low[- ]?sodium|low[- ]?salt|salt[- ]?free|no[- ]salt diet|sodium[- ]restrict\w*|"
            r"blood pressure|hypertensi\w+|heart (?:healthy|diet|patient|condition)|"
            r"kidney|renal|dialysis|congestive heart|watch(?:ing)? (?:my |our |his |her )?(?:salt|sodium))\b",
    "저당": r"\b(?:diabetic|diabetes|blood sugar|sugar[- ]free|no sugar added|splenda|stevia|"
            r"sugar substitute|low[- ]sugar|insulin)\b",
    "다이어트": r"\b(?:weight watchers|ww points|points? plus|lose weight|losing weight|weight loss|"
               r"low[- ]?cal(?:orie)?|calorie count\w*|on a diet|dieting|low[- ]?fat|low[- ]?carb|keto)\b",
    "알레르기": r"\b(?:allerg\w+|celiac|coeliac|gluten[- ]?(?:free|intoleran\w+)|lactose[- ]intoleran\w+|"
               r"dairy[- ]free|egg[- ]free|nut[- ]free|peanut[- ]free|anaphyla\w+)\b",
}

# ── 맛 불만 표현 ─────────────────────────────────────────────
BLAND = (r"\b(?:bland|tasteless|flavou?rless|no flavou?r|lack(?:ed|ing|s)? (?:in )?flavou?r|"
         r"needs? (?:a (?:bit|little|lot) )?(?:more )?salt|needed (?:a (?:bit|little|lot) )?(?:more )?salt|"
         r"under-?salted|under-?seasoned|not salty enough|could use (?:some |more )?salt|"
         r"needs? (?:more )?seasoning|needed (?:more )?seasoning)\b")
# "not bland at all" 처럼 부정된 칭찬은 빼낸다
BLAND_NEG = (r"\b(?:not|never|wasn'?t|isn'?t|aren'?t|weren'?t|far from|anything but|no way)\s+"
             r"(?:\w+\s+){0,2}(?:bland|tasteless|flavou?rless)\b")
NOT_SWEET = (r"\b(?:not (?:very |sweet )?sweet enough|wasn'?t (?:very |sweet )?sweet enough|"
             r"needs? (?:more )?sugar|needed (?:a (?:bit|little|lot) )?(?:more )?sugar|"
             r"not sweet at all|lacked sweetness|could use (?:more |a (?:bit|little) more )?sugar)\b")

# ── 리뷰 속 수정 사례 ────────────────────────────────────────
SALT_MOD = (r"\b(?:(?:used |use |added |add )?(?:less|reduced|half the|halved the|no added|no extra)\s+salt|"
            r"(?:cut(?: back| down)?(?: on)?|omitted|omit|left out|skipped|eliminated|reduced)\s+(?:the |all |some )?salt|"
            r"low[- ]sodium (?:soy|broth|stock|bouillon|beans|tomato\w*|chicken|cheese)|"
            r"salt substitute|no[- ]salt (?:seasoning|added)|mrs\.? dash)\b")
SUGAR_MOD = (r"\b(?:(?:used |use |added |add )?(?:less|reduced|half the|halved the)\s+sugar|"
             r"(?:cut(?: back| down)?(?: on)?|omitted|omit|left out|skipped|reduced)\s+(?:the |all |some )?sugar|"
             r"splenda|stevia|sugar substitute|sugar[- ]free (?:syrup|jello|pudding|chocolate))\b")
ALLERGY_SUB = (r"\b(?:allerg\w+|celiac|intoleran\w+)\b.{0,120}\b(?:instead|substitut\w+|replace\w*|swap\w*|used)\b|"
               r"\b(?:instead|substitut\w+|replace\w*|swap\w*|used)\b.{0,120}\b(?:allerg\w+|celiac|intoleran\w+)\b")

# ── 알레르기 재료 사전 (재료 '항목' 이름 기준, 고위험이라 넓게 잡는다) ─────
ALLERGENS = {
    "땅콩": r"\b(?:peanut\w*|groundnut\w*|arachis|satay)\b",
    "견과류": r"\b(?:almond\w*|walnut\w*|pecan\w*|cashew\w*|pistachio\w*|hazelnut\w*|macadamia\w*|"
              r"brazil nut\w*|pine nut\w*|filbert\w*|praline|marzipan|nutella|mixed nuts?|nuts?)\b",
    "우유": r"\b(?:milk|butter|buttermilk|cream|cheese\w*|yogurt|yoghurt|ghee|whey|casein\w*|"
            r"parmesan|mozzarella|cheddar|ricotta|mascarpone|half-and-half|half and half|sour cream|"
            r"cream cheese|evaporated milk|condensed milk)\b",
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

SAVORY = {"main-dish", "side-dishes", "soups-stews", "stews", "soups", "casseroles", "meat", "poultry",
          "pasta", "rice", "beans", "chicken", "beef", "pork", "seafood", "vegetables", "salads"}
SWEET_TAGS = {"desserts", "cookies-and-brownies", "cakes", "pies-and-tarts", "candy", "beverages",
              "breakfast", "breads", "smoothies", "cocktails", "frozen-desserts"}

# 태그에서 식이 관련만 골라 센다
TAG_RX = re.compile(r"(?:^low-|free|diabet|vegan|vegetarian|healthy|kosher|heart|lactose|high-protein|"
                    r"high-fiber|low-carb|low-calorie|low-sodium|low-fat|low-cholesterol|low-protein)")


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


def pct(a, b):
    return f"{a / b * 100:5.1f}%" if b else "  —  "


def rate_ci(k, n):
    """비율과 95% 신뢰구간(윌슨)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrows", type=int, default=0, help="리뷰 상위 N건만 (0=전체)")
    ap.add_argument("--sodium-dv", type=float, default=SODIUM_DV_MG,
                    help="나트륨 %%DV 의 기준 mg (기본 2300, 구 기준 2400)")
    args = ap.parse_args()
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    # ── 데이터 ────────────────────────────────────────────────
    print("[1/6] 레시피 로딩...")
    rec = pd.read_csv("data/RAW_recipes.csv",
                      usecols=["id", "name", "tags", "nutrition", "ingredients", "n_ingredients"])
    rec = parse_nutrition(rec)
    rec["sodium_mg"] = rec["sodium_pdv"] / 100 * args.sodium_dv
    rec["sugar_g"] = rec["sugar_pdv"] / 100 * SUGAR_DV_G
    rec["ing_list"] = rec["ingredients"].apply(lambda s: [x.lower() for x in parse_list(s)])
    rec["tag_list"] = rec["tags"].apply(parse_list)
    # 영양값이 비정상인 레시피 (1인분 나트륨 5만 mg 같은 값) 표시
    rec["nutri_ok"] = rec["calories"].between(1, 5000) & rec["sodium_pdv"].between(0, 1000)
    # 짠맛이 중요한 '식사류'만 따로 본다. 디저트·음료는 원래 나트륨이 낮고 '싱겁다'는 말도 안 나와서
    # 전체로 보면 저염 효과가 가려진다.
    rec["savory"] = rec["tag_list"].apply(lambda L: bool(SAVORY & set(L)) and not (SWEET_TAGS & set(L)))

    print("[2/6] 리뷰 로딩...")
    kw = {"usecols": ["user_id", "recipe_id", "rating", "review"]}
    if args.nrows:
        kw["nrows"] = args.nrows
    rv = pd.read_csv("data/RAW_interactions.csv", **kw)
    rv = rv.dropna(subset=["review"])
    rv["text"] = rv["review"].astype(str).str.lower()
    rv["rated"] = rv["rating"] > 0           # 0 = 별점 없음

    say("═" * 78)
    say("타겟 사용자 방향 검증")
    say("═" * 78)
    say(f"레시피 {len(rec):,} · 리뷰 {len(rv):,} (별점 있는 리뷰 {rv['rated'].sum():,})")
    say(f"영양값 정상 범위 레시피 {rec['nutri_ok'].sum():,} ({pct(rec['nutri_ok'].sum(), len(rec))})"
        f" · 나트륨 %DV 기준 {args.sodium_dv:.0f} mg")
    say(f"1인분 나트륨 중앙값 {rec.loc[rec.nutri_ok, 'sodium_mg'].median():,.0f} mg · "
        f"칼로리 중앙값 {rec.loc[rec.nutri_ok, 'calories'].median():,.0f} kcal")

    # 레시피별 리뷰 수
    nrev = rv.groupby("recipe_id").size()
    rec["n_reviews"] = rec["id"].map(nrev).fillna(0).astype(int)

    # ── ① 공급 ────────────────────────────────────────────────
    print("[3/6] ① 공급: 타겟별 레시피 수...")
    ok = rec["nutri_ok"]
    supply = {
        "저염 · 1인분 나트륨 ≤140mg (FDA low sodium)": ok & (rec.sodium_mg <= 140),
        "저염 · 1인분 나트륨 ≤600mg (FDA healthy 식사 기준)": ok & (rec.sodium_mg <= 600),
        "저염 · 하루 2,000mg의 1/3 이하 (≤667mg)": ok & (rec.sodium_mg <= 2000 / 3),
        "저염 · 식사류 중 1인분 ≤600mg": ok & rec.savory & (rec.sodium_mg <= 600),
        "  (참고) 식사류 전체": ok & rec.savory,
        "저당 · 1인분 당 ≤5g (%DV 10 이하)": ok & (rec.sugar_pdv <= 10),
        "다이어트 · 1인분 ≤400kcal": ok & (rec.calories <= 400),
        "다이어트 · 1인분 ≤400kcal & 단백질 %DV ≥20": ok & (rec.calories <= 400) & (rec.protein_pdv >= 20),
    }
    for name, rx in ALLERGENS.items():
        crx = re.compile(rx)
        has = rec["ing_list"].apply(lambda L: any(crx.search(x) for x in L))
        rec[f"has_{name}"] = has
        supply[f"알레르기 · {name} 없는 레시피"] = ~has

    rows = []
    say("\n── ① 공급: 조건을 만족하는 레시피 ───────────────────────────────")
    say(f"{'조건':<46}{'레시피':>9}{'비율':>8}{'리뷰≥5':>9}")
    for name, m in supply.items():
        n = int(m.sum())
        n5 = int((m & (rec.n_reviews >= MIN_REVIEWS)).sum())
        rows.append({"조건": name, "레시피": n, "비율%": round(n / len(rec) * 100, 1), f"리뷰{MIN_REVIEWS}건이상": n5})
        say(f"{name:<46}{n:>9,}{pct(n, len(rec)):>8}{n5:>9,}")
    say("\n알레르기 재료가 '들어간' 레시피 비율 (재료명 사전 기준, 넓게 잡음)")
    say("  " + " · ".join(f"{k} {pct(rec[f'has_{k}'].sum(), len(rec)).strip()}" for k in ALLERGENS))

    # 태그
    tags = pd.Series([t for L in rec["tag_list"] for t in L if TAG_RX.search(t)])
    tc = tags.value_counts().head(25)
    say("\n식이 관련 태그 상위 25 (Food.com 작성자가 붙인 태그)")
    for t, c in tc.items():
        rows.append({"조건": f"태그 · {t}", "레시피": int(c), "비율%": round(c / len(rec) * 100, 1)})
        say(f"  {t:<34}{c:>8,}  {pct(c, len(rec))}")
    pd.DataFrame(rows).to_csv("out/target_supply.csv", index=False, encoding="utf-8-sig")

    # 태그와 실제 영양값이 맞는지 (태그만 믿어도 되나)
    if "low-sodium" in set(tags):
        tagged = rec["tag_list"].apply(lambda L: "low-sodium" in L) & ok
        say(f"\n'low-sodium' 태그 레시피 {tagged.sum():,}건의 1인분 나트륨: 중앙값 "
            f"{rec.loc[tagged, 'sodium_mg'].median():,.0f} mg, ≤140mg 비율 "
            f"{pct((rec.loc[tagged, 'sodium_mg'] <= 140).sum(), tagged.sum()).strip()}, "
            f">600mg 비율 {pct((rec.loc[tagged, 'sodium_mg'] > 600).sum(), tagged.sum()).strip()}")

    # ── ② 수요 ────────────────────────────────────────────────
    print("[4/6] ② 수요: 리뷰 속 타겟 사용자...")
    say("\n── ② 수요: 리뷰에 그 조건을 말한 사용자 ───────────────────────────")
    say(f"{'타겟':<10}{'리뷰':>10}{'비율':>8}{'사용자':>9}{'레시피':>9}{'평균별점':>9}{'다른 리뷰':>10}")
    base_rating = rv.loc[rv.rated, "rating"].mean()
    drows, quotes = [], []
    for k, rx in DEMAND.items():
        m = rv["text"].str.contains(rx, regex=True)
        rv[f"d_{k}"] = m
        sub = rv[m]
        r_in = sub.loc[sub.rated, "rating"].mean()
        r_out = rv.loc[~m & rv.rated, "rating"].mean()
        drows.append({"타겟": k, "리뷰": int(m.sum()), "비율%": round(m.mean() * 100, 2),
                      "사용자": sub["user_id"].nunique(), "레시피": sub["recipe_id"].nunique(),
                      "평균별점": round(r_in, 3), "나머지 평균별점": round(r_out, 3)})
        say(f"{k:<10}{int(m.sum()):>10,}{pct(m.sum(), len(rv)):>8}{sub['user_id'].nunique():>9,}"
            f"{sub['recipe_id'].nunique():>9,}{r_in:>9.2f}{r_out:>10.2f}")
        # 예시 리뷰: 짧고 조건이 분명한 것
        ex = sub[sub["review"].str.len().between(60, 320)]
        ex = ex.sample(min(6, len(ex)), random_state=1) if len(ex) else ex
        quotes.append(f"\n## {k} ({int(m.sum()):,}건)")
        for _, r in ex.iterrows():
            quotes.append(f"  [{int(r.rating)}★] {r.review.strip()[:320]}")
    pd.DataFrame(drows).to_csv("out/target_demand.csv", index=False, encoding="utf-8-sig")
    say(f"(전체 평균 별점 {base_rating:.2f})")

    # ── ③ 문제: 조건을 지키면 맛 불만이 늘어나나 ─────────────────
    print("[5/6] ③ 문제 · ④ 해결: 나트륨·당 수준별 맛 불만...")
    rv["bland"] = rv["text"].str.contains(BLAND, regex=True) & ~rv["text"].str.contains(BLAND_NEG, regex=True)
    rv["notsweet"] = rv["text"].str.contains(NOT_SWEET, regex=True)
    rv["salt_mod"] = rv["text"].str.contains(SALT_MOD, regex=True)
    rv["sugar_mod"] = rv["text"].str.contains(SUGAR_MOD, regex=True)
    rv["allergy_sub"] = rv["text"].str.contains(ALLERGY_SUB, regex=True)

    rr = rv.merge(rec.loc[ok, ["id", "sodium_mg", "sugar_g", "sodium_pdv", "sugar_pdv", "calories", "savory"]],
                  left_on="recipe_id", right_on="id", how="inner")
    rr["sodium_dec"] = pd.qcut(rr["sodium_mg"].rank(method="first"), 10, labels=False) + 1
    rr["sugar_dec"] = pd.qcut(rr["sugar_g"].rank(method="first"), 10, labels=False) + 1

    say("\n── ③ 문제: 나트륨이 낮은 레시피일수록 '싱겁다'가 많아지나 ─────────")
    dec_rows = []
    for label, part in [("전체 레시피", rr), ("식사류만 (디저트·음료·빵 제외)", rr[rr.savory])]:
        if len(part) < 1000:
            continue
        part = part.copy()
        part["sodium_dec"] = pd.qcut(part["sodium_mg"].rank(method="first"), 10, labels=False) + 1
        say(f"\n[{label}] 나트륨 10분위(1 = 가장 낮음) · 리뷰 {len(part):,}건")
        say(f"{'분위':>4}{'나트륨 범위(mg)':>20}{'리뷰':>10}{'싱겁다':>9}{'95% CI':>17}{'평균별점':>9}")
        for d, g in part.groupby("sodium_dec"):
            p, lo, hi = rate_ci(int(g.bland.sum()), len(g))
            rt = g.loc[g.rated, "rating"].mean()
            dec_rows.append({"범위": label, "축": "나트륨", "분위": int(d), "최소": g.sodium_mg.min(),
                             "최대": g.sodium_mg.max(), "리뷰": len(g), "불만비율": p, "하한": lo,
                             "상한": hi, "평균별점": rt})
            say(f"{int(d):>4}{g.sodium_mg.min():>9,.0f}–{g.sodium_mg.max():>9,.0f}{len(g):>10,}"
                f"{p * 100:>8.2f}%   [{lo * 100:4.2f}, {hi * 100:4.2f}]{rt:>9.2f}")
        low_b = part[part.sodium_dec == 1].bland.mean()
        mid_b = part[part.sodium_dec.between(4, 7)].bland.mean()
        if mid_b:
            say(f"→ 가장 낮은 분위의 '싱겁다' 비율은 중간 분위(4–7)의 {low_b / mid_b:.2f}배")

    # 별점: 싱겁다고 말한 리뷰의 별점 차이
    b = rv[rv.rated]
    say(f"'싱겁다' 리뷰 평균 별점 {b[b.bland].rating.mean():.2f} vs 나머지 {b[~b.bland].rating.mean():.2f}"
        f" (차이 {b[~b.bland].rating.mean() - b[b.bland].rating.mean():.2f}점)")

    say("\n당 10분위(1 = 가장 낮음) · '덜 달다/더 달아야' 비율")
    for d, g in rr.groupby("sugar_dec"):
        p, lo, hi = rate_ci(int(g.notsweet.sum()), len(g))
        rt = g.loc[g.rated, "rating"].mean()
        dec_rows.append({"범위": "전체 레시피", "축": "당", "분위": int(d), "최소": g.sugar_g.min(), "최대": g.sugar_g.max(),
                         "리뷰": len(g), "불만비율": p, "하한": lo, "상한": hi, "평균별점": rt})
        say(f"{int(d):>4}{g.sugar_g.min():>8.1f}–{g.sugar_g.max():>6.1f} g{len(g):>10,}"
            f"{p * 100:>8.2f}%   [{lo * 100:4.2f}, {hi * 100:4.2f}]{rt:>9.2f}")
    pd.DataFrame(dec_rows).to_csv("out/target_by_decile.csv", index=False, encoding="utf-8-sig")

    # JAR 짠맛 점수가 있으면 함께
    if os.path.exists("out/labeled_rule.csv"):
        lab = pd.read_csv("out/labeled_rule.csv", usecols=lambda c: c in ["recipe_id", "salty", "sweet"])
        lab = lab.merge(rec.loc[ok, ["id", "sodium_mg"]], left_on="recipe_id", right_on="id")
        lab["dec"] = pd.qcut(lab["sodium_mg"].rank(method="first"), 5, labels=False) + 1
        s = lab.dropna(subset=["salty"])
        if len(s):
            say("\nJAR 짠맛 점수(규칙 라벨) · 나트륨 5분위별 평균과 '부족(−)' 비율")
            for d, g in s.groupby("dec"):
                say(f"  {int(d)}분위  n={len(g):>6,}  평균 {g.salty.mean():+.2f}  부족 {pct((g.salty < 0).sum(), len(g))}")

    # ── ④ 해결 여지 ──────────────────────────────────────────
    say("\n── ④ 해결: 저염인데도 '싱겁다'가 적은 레시피가 있나 ─────────────────")
    low = rec[ok & rec.savory & (rec.sodium_mg <= 600) & (rec.n_reviews >= MIN_REVIEWS)].copy()
    br = rv.groupby("recipe_id").agg(n=("bland", "size"), nb=("bland", "sum"),
                                     rating=("rating", lambda x: x[x > 0].mean()))
    low = low.merge(br, left_on="id", right_index=True, how="left")
    low["bland_rate"] = low["nb"] / low["n"]
    say(f"식사류 · 1인분 ≤600mg · 리뷰 {MIN_REVIEWS}건 이상 레시피 {len(low):,}개")
    if len(low):
        say(f"  '싱겁다' 리뷰가 하나도 없는 레시피 {pct((low.nb == 0).sum(), len(low))}"
            f" · 평균 별점 4.5 이상이면서 '싱겁다' 0건 {pct(((low.nb == 0) & (low.rating >= 4.5)).sum(), len(low))}")
        say(f"  '싱겁다' 비율 20% 이상인 레시피 {pct((low.bland_rate >= 0.2).sum(), len(low))}")

        # 재료별: 저염 레시피에서 그 재료가 있으면 '싱겁다' 비율이 얼마나 다른가
        ing_rows = []
        exploded = low[["id", "ing_list", "bland_rate", "n"]].explode("ing_list").dropna()
        cnt = exploded["ing_list"].value_counts()
        common = cnt[cnt >= 30].index
        base = np.average(low["bland_rate"], weights=low["n"])
        ids_by = exploded[exploded.ing_list.isin(common)].groupby("ing_list")["id"].apply(set)
        for ing in common:
            w = low["id"].isin(ids_by[ing])
            r_in = np.average(low.loc[w, "bland_rate"], weights=low.loc[w, "n"])
            r_out = np.average(low.loc[~w, "bland_rate"], weights=low.loc[~w, "n"])
            ing_rows.append({"재료": ing, "레시피": int(w.sum()), "있을때": r_in, "없을때": r_out,
                             "차이": r_in - r_out, "비": r_in / r_out if r_out else np.nan})
        ing = pd.DataFrame(ing_rows).sort_values("차이")
        ing.to_csv("out/target_ingredients.csv", index=False, encoding="utf-8-sig")
        say(f"  (저염 레시피 전체 '싱겁다' 비율 {base * 100:.2f}%)")
        say("  있을 때 '싱겁다'가 가장 적은 재료 15 (레시피 30개 이상, 상관일 뿐 인과 아님)")
        for _, r in ing.head(15).iterrows():
            say(f"    {r['재료']:<28}{r['레시피']:>6}개  {r['있을때'] * 100:5.2f}% vs {r['없을때'] * 100:5.2f}%")
        say("  있을 때 '싱겁다'가 가장 많은 재료 10")
        for _, r in ing.tail(10).iloc[::-1].iterrows():
            say(f"    {r['재료']:<28}{r['레시피']:>6}개  {r['있을때'] * 100:5.2f}% vs {r['없을때'] * 100:5.2f}%")

    # 리뷰 속 수정 사례
    print("[6/6] 리뷰 속 수정 사례...")
    say("\n── ④ 해결: 리뷰에서 직접 줄이거나 바꾼 사례 ──────────────────────")
    for name, col, comp in [("소금 줄임·저염 재료로 바꿈", "salt_mod", "bland"),
                            ("설탕 줄임·대체 감미료", "sugar_mod", "notsweet"),
                            ("알레르기 때문에 재료 바꿈", "allergy_sub", None)]:
        g = rv[rv[col]]
        o = rv[~rv[col]]
        line = (f"{name:<22} {len(g):>7,}건 · 별점 {g.loc[g.rated, 'rating'].mean():.2f}"
                f" (나머지 {o.loc[o.rated, 'rating'].mean():.2f})")
        if comp:
            line += f" · 맛 불만 {pct(g[comp].sum(), len(g)).strip()} (나머지 {pct(o[comp].sum(), len(o)).strip()})"
        say(line)
        if len(g):
            ex = g[g["review"].str.len().between(60, 320)]
            ex = ex.sample(min(5, len(ex)), random_state=2) if len(ex) else ex
            quotes.append(f"\n## 수정 사례 · {name} ({len(g):,}건)")
            for _, r in ex.iterrows():
                quotes.append(f"  [{int(r.rating)}★] {r.review.strip()[:320]}")

    # 겹침: 저염 수요가 있는 사람이 저염 레시피에 리뷰를 남겼나
    if "d_저염" in rv:
        dm = rr[rr["d_저염"]]
        say(f"\n'저염' 언급 리뷰가 달린 레시피의 1인분 나트륨 중앙값 {dm.sodium_mg.median():,.0f} mg"
            f" (전체 리뷰 기준 {rr.sodium_mg.median():,.0f} mg)")

    # ── 그림 ─────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        nd = [r for r in dec_rows if r["축"] == "나트륨"]
        lab_pick = "식사류만 (디저트·음료·빵 제외)" if any(r["범위"].startswith("식사류") for r in nd) else "전체 레시피"
        dd = pd.DataFrame([r for r in nd if r["범위"] == lab_pick])
        fig, ax1 = plt.subplots(figsize=(8, 4.5))
        ax1.bar(dd["분위"], dd["불만비율"] * 100, color="#B0301C", alpha=0.85)
        ax1.errorbar(dd["분위"], dd["불만비율"] * 100,
                     yerr=[(dd["불만비율"] - dd["하한"]) * 100, (dd["상한"] - dd["불만비율"]) * 100],
                     fmt="none", ecolor="#22201D", capsize=3)
        ax1.set_xlabel("sodium per serving decile (1 = lowest)")
        ax1.set_ylabel("% reviews saying bland / needs salt", color="#B0301C")
        ax2 = ax1.twinx()
        ax2.plot(dd["분위"], dd["평균별점"], "o-", color="#3F7F6B")
        ax2.set_ylabel("mean rating", color="#3F7F6B")
        plt.title("Lower-sodium recipes: more 'bland' complaints? (" + ("savory only" if lab_pick != "전체 레시피" else "all") + ")")
        plt.xticks(range(1, 11))
        plt.tight_layout()
        plt.savefig("out/fig_target_sodium.png", dpi=150)
        plt.close()
    except Exception as e:
        say(f"(그림 생략: {e})")

    with open("out/target_check.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open("out/target_quotes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(quotes) + "\n")
    print("\n→ out/target_check.txt (요약) · out/target_quotes.txt (리뷰 예시) · out/fig_target_sodium.png")


if __name__ == "__main__":
    main()