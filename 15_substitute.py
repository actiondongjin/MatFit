"""
15단계: 대체 재료 추천 — 이 재료를 빼야 하면 무엇으로 바꾸나

두 가지 근거를 쓴다.
  ① 리뷰 속 실제 대체 사례 (02_label.py 가 찾은 "X 대신 Y를 썼다" + 결과 성공/부분/실패)
     → 대체 쌍별 성공률과 95% 신뢰구간 하한(윌슨). 사례가 적은 쌍을 과신하지 않는다.
  ② 재료 벡터 유사도 (13_w2v_recommend.py 의 out/w2v_ingr.model)
     → 리뷰 사례가 없는 재료도 "같은 역할의 재료" 후보를 낼 수 있다.
     단, 벡터가 가까운 재료에는 대체재(간장 ↔ 저염 간장)와 같이 쓰는 재료(소금 ↔ 후추)가 섞인다.
     대체재는 한 레시피에 같이 잘 안 들어가고, 같이 쓰는 재료는 같이 들어간다.
     그래서 같은 레시피에 함께 나오는 정도(lift = 같이 나올 확률 ÷ 우연히 같이 나올 확률)가
     1 이상인 후보는 뺀다.

순위는 ①이 있으면 ①의 신뢰구간 하한으로 정하고(데이터가 정한 기준),
①이 부족한 후보는 ②로만 따로 보여준다. 두 점수를 임의 비율로 섞지 않는다.

알레르기: 고른 알레르기에 걸리는 재료는 후보에서 뺀다 (예: 우유 → 아몬드 밀크 OK, 버터 X).
식이 제약: 저염이면 소금 · 간장류, 저당이면 설탕류, 다이어트면 버터 · 오일 · 크림류의 대체를 모아 보여준다.

입력
  out/labeled_rule.csv      (02_label.py --mode rule)
  out/w2v_ingr.model        (선택, 13_w2v_recommend.py)
출력
  out/substitutes.txt       ★ 요약
  out/substitute_pairs.csv  대체 쌍별 성공률 · 신뢰구간 · 평균 별점
실행
  python 15_substitute.py
  python 15_substitute.py --item butter --avoid 우유
  python 15_substitute.py --item "peanut butter"
"""

import argparse
import ast
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("out", exist_ok=True)

SCORE = {"success": 1.0, "partial": 0.5, "fail": 0.0}

ALLERGENS = {
    "땅콩": r"\b(?:peanut\w*|groundnut\w*|arachis|satay)\b",
    "견과류": r"\b(?:almond\w*|walnut\w*|pecan\w*|cashew\w*|pistachio\w*|hazelnut\w*|macadamia\w*|"
             r"pine nuts?|brazil nuts?|nuts?)\b",
    "우유": r"\b(?:milk|butter|buttermilk|cream|cheese\w*|yogurt|yoghurt|ghee|whey|casein\w*|"
           r"sour cream|half[- ]and[- ]half|parmesan|mozzarella|cheddar|ricotta|feta|swiss)\b",
    "달걀": r"\b(?:eggs?|egg whites?|egg yolks?|egg beaters|mayonnaise|mayo|meringue)\b",
    "밀(글루텐)": r"\b(?:flour|wheat|bread\w*|pasta|spaghetti|macaroni|noodles?|couscous|"
               r"barley|rye|semolina|cracker\w*|tortillas?|pie crust|biscuit\w*|panko|soy sauce)\b",
    "대두": r"\b(?:soy\w*|tofu|edamame|miso|tempeh|soybean\w*|tamari)\b",
    "갑각류·조개": r"\b(?:shrimp\w*|prawn\w*|crab\w*|lobster\w*|crawfish|crayfish|clams?|mussels?|"
                  r"oysters?|scallops?)\b",
    "생선": r"\b(?:fish|salmon|tuna|cod|tilapia|halibut|anchov\w*|sardine\w*|trout|haddock|"
            r"mackerel|catfish|snapper|fish sauce|worcestershire)\b",
    "참깨": r"\b(?:sesame\w*|tahini)\b",
}
ALIAS = {"밀": "밀(글루텐)", "글루텐": "밀(글루텐)", "갑각류": "갑각류·조개", "조개": "갑각류·조개",
         "peanut": "땅콩", "nut": "견과류", "milk": "우유", "dairy": "우유", "egg": "달걀",
         "gluten": "밀(글루텐)", "wheat": "밀(글루텐)", "soy": "대두", "shellfish": "갑각류·조개",
         "fish": "생선", "sesame": "참깨"}
# 식이 제약별로 줄이거나 바꾸게 되는 재료
DIET_ITEMS = {
    "저염": ["salt", "soy sauce", "chicken broth", "beef broth", "stock", "bacon", "ham", "sausage", "cheese", "parmesan"],
    "저당": ["sugar", "white sugar", "brown sugar", "powdered sugar", "honey", "maple syrup", "molasses"],
    "다이어트": ["butter", "oil", "vegetable oil", "cream", "heavy cream", "sour cream", "cream cheese",
              "cheese", "mayonnaise", "whole milk", "ground beef", "bacon"],
}
KO = {"salt": "소금", "soy sauce": "간장", "sugar": "설탕", "butter": "버터", "oil": "오일", "milk": "우유",
      "egg": "달걀", "cream": "크림", "sour cream": "사워크림", "honey": "꿀", "flour": "밀가루",
      "peanut butter": "땅콩버터", "heavy cream": "생크림", "cheese": "치즈"}


def wilson_lower(k, n, z=1.96):
    if n == 0:
        return np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0.0)


def allergen_hit(item, keys):
    return any(re.search(ALLERGENS[k], item, re.I) for k in keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/labeled_rule.csv")
    ap.add_argument("--item", type=str, help="바꿀 재료 (영어, 예: butter, soy sauce)")
    ap.add_argument("--avoid", type=str, default="", help="알레르기: 땅콩,우유 ... (후보에서 제외)")
    ap.add_argument("--min-cases", type=int, default=3, help="리뷰 근거로 인정할 최소 사례 수")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-sim", type=float, default=0.55, help="재료 벡터 후보 최소 코사인 유사도")
    ap.add_argument("--min-df", type=int, default=100, help="재료 벡터 후보가 들어간 최소 레시피 수")
    args = ap.parse_args()

    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(str(s))

    if not os.path.exists(args.input):
        raise SystemExit(f"{args.input} 이 없습니다. python 01_filter.py → python 02_label.py --mode rule 을 먼저 돌리세요.")
    df = pd.read_csv(args.input, usecols=lambda c: c in {"sub_from", "sub_to", "sub_outcome", "rating", "recipe_id", "user_id"})
    if not {"sub_from", "sub_to", "sub_outcome"}.issubset(df.columns):
        raise SystemExit("대체 컬럼(sub_from/sub_to/sub_outcome)이 없습니다. 02_label.py 를 다시 돌리세요.")
    d = df.dropna(subset=["sub_from", "sub_to", "sub_outcome"]).copy()
    d["sub_from"] = d["sub_from"].str.lower().str.strip()
    d["sub_to"] = d["sub_to"].str.lower().str.strip()
    d = d[d["sub_from"] != d["sub_to"]]
    d["score"] = d["sub_outcome"].map(SCORE)

    g = d.groupby(["sub_from", "sub_to"]).agg(사례수=("score", "size"), 성공점수합=("score", "sum"),
                                              평균별점=("rating", lambda r: r[r > 0].mean()))
    g = g.reset_index()
    g["성공률"] = (g["성공점수합"] / g["사례수"]).round(3)
    g["신뢰하한"] = [round(wilson_lower(k, n), 3) for k, n in zip(g["성공점수합"], g["사례수"])]
    g["평균별점"] = g["평균별점"].round(2)
    g = g.sort_values(["신뢰하한", "사례수"], ascending=False)
    g.drop(columns="성공점수합").to_csv("out/substitute_pairs.csv", index=False, encoding="utf-8-sig")

    w2v = None
    if os.path.exists("out/w2v_ingr.model"):
        try:
            from gensim.models import Word2Vec
            w2v = Word2Vec.load("out/w2v_ingr.model")
        except Exception as e:
            print("재료 벡터를 못 읽음:", e)

    # 레시피별 재료 집합 (같이 쓰는 재료를 걸러내는 데 쓴다)
    ing_sets, ing_df = None, None
    if w2v is not None and os.path.exists("data/RAW_recipes.csv"):
        raw = pd.read_csv("data/RAW_recipes.csv", usecols=["ingredients"])["ingredients"]
        ing_sets = []
        for x in raw:
            try:
                ing_sets.append({t.strip().lower() for t in ast.literal_eval(x)})
            except Exception:
                ing_sets.append(set())
        ing_df = Counter(t for S in ing_sets for t in S)
        inv = {}
        for i, S in enumerate(ing_sets):
            for t in S:
                inv.setdefault(t, set()).add(i)

    def lift(a, b):
        if not ing_sets or ing_df.get(a, 0) == 0 or ing_df.get(b, 0) == 0:
            return np.nan
        both = len(inv[a] & inv[b])
        return both * len(ing_sets) / (ing_df[a] * ing_df[b])

    avoid = [ALIAS.get(a.strip(), a.strip()) for a in args.avoid.split(",") if a.strip()]
    avoid = [a for a in avoid if a in ALLERGENS]

    def suggest(item, k=args.k):
        """한 재료의 대체 후보: 리뷰 근거 순위 + 재료 벡터 후보."""
        ev = g[(g["sub_from"] == item) & (g["사례수"] >= args.min_cases)]
        if avoid:
            ev = ev[[not allergen_hit(t, avoid) for t in ev["sub_to"]]]
        ev = ev.head(k)
        vec = []
        tok = item.replace(" ", "_")
        if w2v is not None and tok in w2v.wv:
            seen = set(ev["sub_to"])
            for t, s in w2v.wv.most_similar(tok, topn=60):
                name = t.replace("_", " ")
                if s < args.min_sim:
                    break
                if name in seen or item in name or name in item:
                    continue
                if avoid and allergen_hit(name, avoid):
                    continue
                if ing_df is not None and ing_df.get(name, 0) < args.min_df:   # 드문 재료 · 비식품 잡음 제외
                    continue
                lf = lift(item, name)
                if not np.isnan(lf) and lf >= 1.0:      # 같이 쓰는 재료 → 대체재가 아님
                    continue
                vec.append((name, s))
                if len(vec) >= k:
                    break
        return ev, vec

    def show(item, title=None):
        ev, vec = suggest(item)
        say(f"\n▶ {title or item}" + (f"  (제외 알레르기: {', '.join(avoid)})" if avoid else ""))
        if len(ev):
            say("  리뷰 근거 (성공률 · 95% 하한 · 사례 · 평균 별점)")
            for _, r in ev.iterrows():
                say(f"    → {r['sub_to']:<22} {r['성공률']:.2f} · {r['신뢰하한']:.2f} · {int(r['사례수']):>4}건 · ★{r['평균별점']}")
        else:
            say(f"  리뷰 근거 없음 (사례 {args.min_cases}건 이상인 대체 쌍이 없음)")
        if vec:
            say("  재료 벡터 후보 (리뷰 근거 부족 · 비슷한 자리에 쓰이지만 같이 쓰이지는 않는 재료)")
            say("    " + ", ".join(f"{n}({s:.2f})" for n, s in vec))

    say("═" * 78)
    say("대체 재료 추천")
    say("═" * 78)
    nrev = df["sub_to"].notna().sum()
    say(f"대체를 언급한 리뷰 {nrev:,}건 · 결과(성공/부분/실패)까지 잡힌 리뷰 {len(d):,}건 · 대체 쌍 {len(g):,}개")
    if len(d):
        vc = d["sub_outcome"].value_counts(normalize=True)
        say(f"결과 분포  성공 {vc.get('success', 0) * 100:.0f}% · 부분 {vc.get('partial', 0) * 100:.0f}% · "
            f"실패 {vc.get('fail', 0) * 100:.0f}%")

    if args.item:
        show(args.item.lower().strip())
    else:
        top = g[g["사례수"] >= max(args.min_cases, 5)]
        say(f"\n── 잘 통하는 대체 (사례 {max(args.min_cases, 5)}건 이상, 95% 하한 순) ──")
        for _, r in top.head(12).iterrows():
            say(f"  {r['sub_from']:>16} → {r['sub_to']:<18} {r['성공률']:.2f} [{r['신뢰하한']:.2f}]  n={int(r['사례수'])}")
        say("\n── 잘 안 통하는 대체 ──")
        for _, r in top.sort_values("성공률").head(6).iterrows():
            say(f"  {r['sub_from']:>16} → {r['sub_to']:<18} {r['성공률']:.2f} [{r['신뢰하한']:.2f}]  n={int(r['사례수'])}")

        say("\n══ 식이 제약별 ══")
        for diet, items in DIET_ITEMS.items():
            have = [i for i in items if (g["sub_from"] == i).any() or (w2v is not None and i.replace(" ", "_") in w2v.wv)]
            say(f"\n[{diet}]")
            for i in have[:3]:
                show(i, f"{KO.get(i, i)} ({i})")
            if not have:
                say("  해당 재료의 대체 근거 없음")

        say("\n══ 알레르기별: 사람들이 실제로 바꾼 재료 ══")
        for key, rx in ALLERGENS.items():
            sub = g[g["sub_from"].str.contains(rx, regex=True) & ~g["sub_to"].str.contains(rx, regex=True)
                    & (g["사례수"] >= args.min_cases)]
            if len(sub):
                say(f"  {key:<8} " + " · ".join(f"{a}→{b}({r:.2f}, n={int(n)})" for a, b, r, n in
                                              sub[["sub_from", "sub_to", "성공률", "사례수"]].head(4).itertuples(index=False)))
            else:
                say(f"  {key:<8} 사례 {args.min_cases}건 이상인 대체 없음")

    # ══ 검증 ① 재료 벡터 후보가 리뷰에서 성공한 대체를 찾아내나 ══
    if w2v is not None and ing_sets is not None:
        good = g[(g["사례수"] >= 3) & (g["성공률"] >= 0.8)]
        good = good[[a.replace(" ", "_") in w2v.wv and b.replace(" ", "_") in w2v.wv for a, b in zip(good["sub_from"], good["sub_to"])]]
        rec_raw, rec_flt, leak, n_flt = [], [], [], []
        for a, grp in good.groupby("sub_from"):
            nb = [(t.replace("_", " "), sc) for t, sc in w2v.wv.most_similar(a.replace(" ", "_"), topn=200)]
            raw = [t for t, _ in nb[:20]]
            flt = []
            for t, sc in nb:
                if ing_df.get(t, 0) < args.min_df:
                    continue
                lf = lift(a, t)
                if not np.isnan(lf) and lf >= 1.0:
                    continue
                flt.append(t)
                if len(flt) >= 20:
                    break
            targets = set(grp["sub_to"])
            rec_raw.append(len(targets & set(raw)) / len(targets))
            rec_flt.append(len(targets & set(flt)) / len(targets))
            lfs = [lift(a, t) for t in raw]
            leak.append(np.mean([x >= 1.0 for x in lfs if not np.isnan(x)]) if lfs else np.nan)
            n_flt.append(len(flt))
        if rec_raw:
            say("\n══ 검증 ① 재료 벡터가 '리뷰에서 성공한 대체'를 상위 20개 안에 찾나 ══")
            say(f"  대상: 성공률 0.8 이상 · 사례 3건 이상 대체 쌍 {len(good):,}개 (바꾸는 재료 {len(rec_raw)}개)")
            say(f"  벡터 이웃 그대로       재현율 {np.mean(rec_raw):.3f} · 이웃 중 '같이 쓰는 재료'(lift≥1) 비율 {np.nanmean(leak) * 100:.0f}%")
            say(f"  같이 쓰는 재료 제외 후  재현율 {np.mean(rec_flt):.3f} (후보 평균 {np.mean(n_flt):.1f}개)")
            say("  해석: 제외 후 재현율이 같거나 높으면, lift 필터가 대체재는 남기고 함께 쓰는 재료만 걸렀다는 뜻")

    # ══ 검증 ② 대체한 리뷰의 별점이 그 레시피 평소 별점보다 낮은가 ══
    if os.path.exists("data/RAW_interactions.csv") and "user_id" in d.columns:
        raw = pd.read_csv("data/RAW_interactions.csv", usecols=["user_id", "recipe_id", "rating"])
        raw = raw[raw["rating"] > 0]
        agg = raw.groupby("recipe_id")["rating"].agg(["sum", "count"])
        dd = d[d["rating"] > 0].join(agg, on="recipe_id")
        dd["others_n"] = dd["count"] - 1
        dd = dd[dd["others_n"] >= 3]
        dd["delta"] = dd["rating"] - (dd["sum"] - dd["rating"]) / dd["others_n"]
        if len(dd):
            say("\n══ 검증 ② 대체한 리뷰의 별점 − 같은 레시피 다른 리뷰 평균 ══")
            rng = np.random.default_rng(0)
            for name, part in [("전체", dd)] + [(o, dd[dd["sub_outcome"] == o]) for o in ("success", "partial", "fail")]:
                if len(part) < 5:
                    continue
                bs = [part["delta"].to_numpy()[rng.integers(0, len(part), len(part))].mean() for _ in range(500)]
                say(f"  {name:<8} {len(part):>5,}건 · 평균 차이 {part['delta'].mean():+.3f} "
                    f"[95% {np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
            say("  해석: 성공이라고 쓴 대체도 별점이 레시피 평균보다 낮으면, 리뷰어의 '성공' 표현이 낙관적이라는 뜻")

    with open("out/substitutes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n→ out/substitutes.txt")


if __name__ == "__main__":
    main()
