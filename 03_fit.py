"""
3단계: 속성마다 레시피 강도와 사용자 기준선을 분리한다. ★ 핵심 ★

모델 (속성마다 독립적으로)
    관측 점수(u, i) = 전체 평균 + 레시피 강도(i) − 사용자 기준선(u) + 오차

    전체 평균(μ)을 따로 두는 이유: 강도·기준선은 λ 때문에 0 쪽으로 당겨지는데,
    축의 평균이 0이 아니면(예: 단맛은 +2·0에 몰려 평균 ≈ +0.9) 리뷰가 적은
    레시피의 예측이 0 쪽으로 끌려가 전체 평균보다도 나빠진다.
    저장하는 레시피 강도는 μ + 강도(i) 라서 −2~+2 JAR 척도 그대로 읽힌다.

외부 검증도 속성마다 붙는다.
    단맛 강도    ↔ 당류 PDV
    짠맛 강도    ↔ 나트륨 PDV
    기름짐 강도  ↔ 지방 PDV
    난이도 강도  ↔ 조리 단계 수
    조리시간     ↔ 표기 분
    맵기 강도    ↔ 매운 재료 수

출력
  out/summary.csv            속성별 성능 한 장 요약  ★ 발표용 ★
  out/strength_<속성>.csv    레시피별 강도
  out/baseline_<속성>.csv    사용자별 기준선
  out/fig_summary.png        속성별 개선율 막대  ★ 발표용 ★
  out/fig_validation.png     외부 검증 상관 막대 ★ 발표용 ★

실행
  python 03_fit.py --input out/labeled_rule.csv
  python 03_fit.py --input out/labeled_rule.csv --min-user 3 --min-recipe 2
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C


def als(df, col, n_iter=30, lam=3.0, use_user=True):
    users = {u: k for k, u in enumerate(df["user_id"].unique())}
    recipes = {r: k for k, r in enumerate(df["recipe_id"].unique())}
    ui = df["user_id"].map(users).to_numpy(dtype=np.int64)
    ri = df["recipe_id"].map(recipes).to_numpy(dtype=np.int64)
    y = df[col].to_numpy(dtype=float)

    s = np.zeros(len(recipes))
    t = np.zeros(len(users))
    if not use_user:                      # 레시피 강도만: 사람 기준선 없이 한 번에 계산
        s = (np.bincount(ri, weights=y, minlength=len(recipes))
             / (np.bincount(ri, minlength=len(recipes)) + lam))
        return users, recipes, s, t
    for _ in range(n_iter):
        s = (np.bincount(ri, weights=y + t[ui], minlength=len(recipes))
             / (np.bincount(ri, minlength=len(recipes)) + lam))
        t = (np.bincount(ui, weights=s[ri] - y, minlength=len(users))
             / (np.bincount(ui, minlength=len(users)) + lam))
    return users, recipes, s, t - t.mean()


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def prune(df, col, min_user, min_recipe):
    d = df.dropna(subset=[col, "user_id", "recipe_id"]).copy()
    for _ in range(10):
        n0 = len(d)
        d = d[d.groupby("user_id")[col].transform("size") >= min_user]
        d = d[d.groupby("recipe_id")[col].transform("size") >= min_recipe]
        if len(d) == n0:
            break
    return d


def remove_stale(key):
    """이번 실행에서 결과가 안 나온 축의 옛 파일을 지운다.
    지우지 않으면 앱이 규칙을 고치기 전의 옛 점수를 계속 보여준다."""
    import os
    for pre in ("strength", "baseline"):
        f = f"out/{pre}_{key}.csv"
        if os.path.exists(f):
            os.remove(f)
            print(f"  (옛 파일 삭제: {f})")


def fit_one(df, key, args):
    d = prune(df, key, 1 if args.recipe_only else args.min_user, args.min_recipe)
    row = {"속성": C.ko(key), "key": key, "리뷰": len(d),
           "리뷰어": d["user_id"].nunique() if len(d) else 0,
           "레시피": d["recipe_id"].nunique() if len(d) else 0}
    if len(d) < 200:
        row.update({"상태": "데이터 부족"})
        remove_stale(key)
        return row, None

    rng = np.random.default_rng(42)
    te = rng.random(len(d)) < 0.2
    train, test = d[~te], d[te]
    if len(train) < 100:
        row.update({"상태": "데이터 부족"})
        remove_stale(key)
        return row, None

    mu = float(train[key].mean())
    users, recipes, s, t = als(train.assign(**{key: train[key] - mu}), key, lam=args.lam,
                               use_user=not args.recipe_only)
    test = test[test.recipe_id.isin(recipes)]
    if not args.recipe_only:
        test = test[test.user_id.isin(users)]
    if len(test) < 30:
        row.update({"상태": "검증셋 부족"})
        remove_stale(key)
        return row, None

    su = test["recipe_id"].map(recipes).map(lambda k: s[k]).to_numpy()
    tu = test["user_id"].map(users).map(lambda k: t[int(k)] if k == k else 0.0).to_numpy()
    y = test[key].to_numpy(float)

    base = rmse(y, np.full_like(y, train[key].mean()))
    only = rmse(y, mu + su)
    full = rmse(y, mu + su - tu)

    row.update({
        "전체평균": round(base, 3),
        "레시피만": round(only, 3),
        "보정": round(full, 3),
        "보정개선%": round((1 - full / only) * 100, 1) if only > 0 else 0.0,
        "기준선대비%": round((1 - full / base) * 100, 1) if base > 0 else 0.0,
        "상태": "기준선 상회" if full < base else "기준선 미달",
    })

    # 외부 검증
    meta = d.drop_duplicates("recipe_id").set_index("recipe_id")
    rs = pd.DataFrame({"recipe_id": list(recipes),
                       "strength": mu + s[list(recipes.values())]})
    rs["n_reviews"] = rs["recipe_id"].map(train.groupby("recipe_id").size()).fillna(0).astype(int)
    rs["name"] = rs["recipe_id"].map(meta["name"])
    v = C.BIPOLAR[key]["validate"]
    corr = np.nan
    if v and v[0] in meta.columns:
        rs[v[0]] = rs["recipe_id"].map(meta[v[0]])
        ok = rs[["strength", v[0]]].dropna()
        if len(ok) > 30 and ok[v[0]].nunique() > 1 and ok["strength"].std() > 0:
            corr = float(ok["strength"].corr(ok[v[0]]))
    row["검증대상"] = v[1] if v else "—"
    row["검증상관"] = round(corr, 3) if corr == corr else None
    if key == "spicy" and "n_spicy_ing" in meta.columns:
        rs["n_spicy_ing"] = rs["recipe_id"].map(meta["n_spicy_ing"])
        ok2 = rs[["strength", "n_spicy_ing"]].dropna()
        if len(ok2) > 30 and ok2["n_spicy_ing"].nunique() > 1:
            row["보조상관(항목수)"] = round(float(ok2["strength"].corr(ok2["n_spicy_ing"])), 3)

    rs.sort_values("strength", ascending=False).to_csv(
        f"out/strength_{key}.csv", index=False)
    pd.DataFrame({"user_id": list(users),
                  "baseline": t[list(users.values())]}).to_csv(
        f"out/baseline_{key}.csv", index=False)
    return row, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/labeled_rule.csv")
    ap.add_argument("--min-user", type=int, default=3)
    ap.add_argument("--min-recipe", type=int, default=2)
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--recipe-only", action="store_true",
                    help="사람 기준선 없이 레시피 강도만 (리뷰어 조건 없음 → 더 많은 레시피·축)")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    rows, spreads = [], {}
    for key in C.KEYS:
        if key not in df.columns:
            continue
        row, t = fit_one(df, key, args)
        rows.append(row)
        if t is not None:
            spreads[key] = t
        print(f"{row['속성']:<14} 리뷰 {row['리뷰']:>6,}  {row.get('상태','')}"
              + (f"  보정 {row.get('보정','-')} vs 평균 {row.get('전체평균','-')}"
                 if "보정" in row else ""))

    summ = pd.DataFrame(rows)
    summ.to_csv("out/summary.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    cols = [c for c in ["속성", "리뷰", "리뷰어", "레시피", "전체평균",
                        "레시피만", "보정", "기준선대비%", "검증대상",
                        "검증상관", "상태"] if c in summ.columns]
    print(summ[cols].to_string(index=False))
    print("=" * 78)
    ok = summ[summ.get("상태", "") == "기준선 상회"]
    print(f"\n기준선을 넘은 속성: {len(ok)} / {len(summ)}")
    if len(ok):
        print("  " + ", ".join(ok["속성"].tolist()))

    # ── 그림 1: 속성별 기준선 대비 개선율 ────────────────────
    d = summ.dropna(subset=["기준선대비%"]) if "기준선대비%" in summ else pd.DataFrame()
    if len(d):
        plt.figure(figsize=(9, 5))
        colors = ["#3F7F6B" if v > 0 else "#B0301C" for v in d["기준선대비%"]]
        plt.barh(d["key"], d["기준선대비%"], color=colors)
        plt.axvline(0, color="#22201D", lw=1.5)
        plt.xlabel("improvement over global mean  (%)")
        plt.title("Which attributes can be personalized?")
        plt.tight_layout(); plt.savefig("out/fig_summary.png", dpi=150); plt.close()

    # ── 그림 2: 외부 검증 상관 ───────────────────────────────
    d2 = summ.dropna(subset=["검증상관"]) if "검증상관" in summ else pd.DataFrame()
    if len(d2):
        plt.figure(figsize=(9, 4.5))
        plt.barh(d2["key"], d2["검증상관"], color="#D99A1F")
        plt.axvline(0, color="#22201D", lw=1.5)
        plt.xlabel("correlation with objective recipe data")
        plt.title("Do text-derived estimates match the actual recipe?")
        plt.tight_layout(); plt.savefig("out/fig_validation.png", dpi=150); plt.close()

    # ── 그림 3: 속성별 사용자 기준선 분포 ────────────────────
    if spreads:
        n = len(spreads)
        cols_n = min(5, n)
        rows_n = (n + cols_n - 1) // cols_n
        fig, axes = plt.subplots(rows_n, cols_n,
                                 figsize=(3.1 * cols_n, 2.6 * rows_n))
        axes = np.atleast_1d(axes).ravel()
        for ax, (k, t) in zip(axes, spreads.items()):
            ax.hist(t, bins=30, color="#B0301C")
            ax.set_title(k, fontsize=10)
            ax.set_yticks([])
        for ax in axes[len(spreads):]:
            ax.axis("off")
        fig.suptitle("User baselines differ, attribute by attribute")
        fig.tight_layout()
        fig.savefig("out/fig_baselines.png", dpi=150)
        plt.close(fig)

    print("\n→ out/summary.csv, out/fig_summary.png, "
          "out/fig_validation.png, out/fig_baselines.png")


if __name__ == "__main__":
    main()
