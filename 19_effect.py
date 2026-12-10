"""
19단계: 기대효과 — 우리 추천을 따르면 한 끼에 얼마나 줄고, 맛 · 별점은 유지되는가

비교 (같은 메뉴, 같은 알레르기 조건)
  그냥 고를 때 : 식이 제약 없이 그 메뉴를 인기순으로 고른 상위 10개   (보통 사람이 검색해서 고르는 방식)
  우리 추천    : 식이 제약(한 끼 권장량 상한)을 건 최종 추천 상위 10개

메뉴 20개 × 식이 제약 3개 (저염 · 저당 · 다이어트) 마다
  · 한 끼 나트륨 / 당류 / 칼로리 평균  →  감소량 · 감소율 · 하루 권장량 대비 % · 하루 세 끼 기준 감소량
  · 맛이 적당했다는 평 (평균 대비 배수) · 평균 별점  →  유지되는가

입력  data/RAW_*.csv · out/recipe_vecs.npz (13번) · out/labeled_rule.csv · out/taste_smoothed.csv(있으면)
출력  out/effect.txt (발표용 요약) · out/effect.csv (메뉴별 전체)

실행  python 19_effect.py
"""

import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
spec = importlib.util.spec_from_file_location("rec13", os.path.join(HERE, "13_w2v_recommend.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

MENUS = ["chicken", "beef", "pork", "shrimp", "salmon", "pasta", "soup", "salad", "curry", "casserole",
         "potato", "rice", "bread", "muffin", "cookie", "cake", "brownie", "pie", "pancake", "stew"]
DIETS = {"저염": ("sodium_mg", "sodium_mg", "나트륨", "mg", M.SODIUM_DV_MG),
         "저당": ("sugar_g", "sugar_g", "당류", "g", M.SUGAR_DV_G),
         "다이어트": ("kcal", "calories", "칼로리", "kcal", 2000)}
K = 10

out_lines = []


def say(s=""):
    print(s)
    out_lines.append(s)


def main():
    t0 = time.time()
    if not os.path.exists("out/recipe_vecs.npz"):
        sys.exit("out/recipe_vecs.npz 가 없습니다. 먼저 python 13_w2v_recommend.py")
    M.USE_SMOOTHED[0] = True
    rec, rv = M.load(None)
    z = np.load("out/recipe_vecs.npz")
    rec = rec.set_index("id").loc[z["ids"]].reset_index()
    rec = M.recipe_stats(rec, rv)
    R = M.Recommender(rec, z["ingr"], z["item"], z["has_item"], 0.5)
    M.FINAL_CFG["lam"] = M.FINAL_LAMBDA

    rows = []
    for d, (key, col, nm, unit, dv) in DIETS.items():
        axes = M.DIET_AXES[key]
        tv = R.taste(axes)
        t_avg = float(np.nanmean(tv[R.pop >= 3]))
        lim = M.MEAL_DEFAULT[key]
        for q in MENUS:
            bc = R.candidates(query=q)
            bc = bc[R.pop[bc] >= 3]
            if len(bc) < K:
                continue
            base = bc[np.argsort(-R.pop[bc])[:K]]
            kw = {"sodium_max": None, "kcal_max": None, "sugar_max": None}
            kw[{"sodium_mg": "sodium_max", "sugar_g": "sugar_max", "kcal": "kcal_max"}[key]] = lim
            res = R.recommend([], k=K, min_reviews=3, axes=axes, query=q, **kw)
            n_ok = int((R.pop[R.candidates(query=q, **kw)] >= 3).sum())
            if len(res) == 0:
                rows.append({"제약": d, "메뉴": q, "후보": n_ok, "추천수": 0})
                continue
            b_v, r_v = rec[col].to_numpy()[base].mean(), res[col].mean()
            rows.append({
                "제약": d, "메뉴": q, "후보": n_ok, "추천수": len(res),
                "그냥": b_v, "추천": r_v, "감소": b_v - r_v, "감소율": (b_v - r_v) / b_v if b_v > 0 else np.nan,
                "그냥_DV%": b_v / dv * 100, "추천_DV%": r_v / dv * 100,
                "맛_그냥": np.nanmean(tv[base]) / t_avg, "맛_추천": np.nanmean(res["taste"].astype(float)) / t_avg,
                "별점_그냥": rec["rating_bayes"].to_numpy()[base].mean(), "별점_추천": res["rating_bayes"].mean(),
                "리뷰_그냥": np.median(R.pop[base]), "리뷰_추천": res["n_reviews"].median(),
            })
    df = pd.DataFrame(rows)
    df.to_csv("out/effect.csv", index=False, encoding="utf-8-sig")

    say("═" * 78)
    say("기대효과 · 같은 메뉴를 ‘그냥 고를 때(인기순)’ vs ‘우리 추천(한 끼 권장량 상한)’  상위 10개 평균")
    say("═" * 78)
    for d, (key, col, nm, unit, dv) in DIETS.items():
        g = df[(df["제약"] == d) & (df["추천수"] > 0)]
        if g.empty:
            continue
        say(f"\n■ {d} ({nm}, 상한 {M.MEAL_DEFAULT[key]}{unit} · 메뉴 {len(g)}개)")
        say(f"  한 끼 {nm}   그냥 {g['그냥'].mean():,.0f}{unit} → 추천 {g['추천'].mean():,.0f}{unit}  "
            f"(평균 −{g['감소'].mean():,.0f}{unit}, 감소율 중앙값 {g['감소율'].median() * 100:.0f}%)")
        say(f"  하루 권장량 대비   {g['그냥_DV%'].mean():.0f}% → {g['추천_DV%'].mean():.0f}%   "
            f"· 하루 세 끼면 약 {g['감소'].mean() * 3:,.0f}{unit} 덜 먹음")
        say(f"  맛이 적당했다는 평  그냥 평균의 {g['맛_그냥'].mean():.2f}배 → 추천 {g['맛_추천'].mean():.2f}배   "
            f"· 별점 {g['별점_그냥'].mean():.2f} → {g['별점_추천'].mean():.2f}")
        say(f"  추천 레시피 리뷰 수 중앙값  그냥 {g['리뷰_그냥'].median():.0f} → 추천 {g['리뷰_추천'].median():.0f}")
        best = g.sort_values("감소율", ascending=False).head(3)
        say("  감소율 큰 메뉴     " + " · ".join(f"{r.메뉴} {r.그냥:,.0f}→{r.추천:,.0f}{unit}" for r in best.itertuples()))
    none = df[df["추천수"] == 0]
    if len(none):
        say("\n조건을 만족하는 레시피가 없는 메뉴: " + ", ".join(f"{r.제약}·{r.메뉴}" for r in none.itertuples()))
    say("\n※ 의학적 효과가 아니라 한 끼 영양 섭취량 비교. 1인분 영양값은 Food.com 표기(%DV → mg · g 환산).")
    say(f"소요 {time.time() - t0:.0f}초")
    open("out/effect.txt", "w", encoding="utf-8").write("\n".join(out_lines))


if __name__ == "__main__":
    main()