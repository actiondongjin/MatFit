"""
4단계(진단): 속성마다 신호가 있는지, 정규화를 어디에 두어야 하는지.

보정이 효과가 없을 때 파라미터를 추측으로 만지기 전에 이걸 본다.

  ICC(레시피) = 레시피 간 분산 / 전체 분산
      0.05 미만  → 그 속성은 레시피마다 다르지 않다 = 라벨이 잡음
      0.05 이상  → 신호 있음. 모델이나 관측량 문제

출력
  out/diagnose.txt      속성별 진단표   ★ 발표용 ★
  out/fig_icc.png       속성별 ICC 막대 ★ 발표용 ★
  out/fig_lam_<속성>.png

실행
  python 04_diagnose.py --input out/labeled_rule.csv
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C


def als(df, col, n_iter=30, lam=3.0):
    users = {u: k for k, u in enumerate(df["user_id"].unique())}
    recipes = {r: k for k, r in enumerate(df["recipe_id"].unique())}
    ui = df["user_id"].map(users).to_numpy(dtype=np.int64)
    ri = df["recipe_id"].map(recipes).to_numpy(dtype=np.int64)
    y = df[col].to_numpy(dtype=float)
    s = np.zeros(len(recipes)); t = np.zeros(len(users))
    for _ in range(n_iter):
        s = (np.bincount(ri, weights=y + t[ui], minlength=len(recipes))
             / (np.bincount(ri, minlength=len(recipes)) + lam))
        t = (np.bincount(ui, weights=s[ri] - y, minlength=len(users))
             / (np.bincount(ui, minlength=len(users)) + lam))
    return users, recipes, s, t - t.mean()


def icc(df, key, col):
    """급내상관. 같은 key 안에서 점수가 서로 얼마나 비슷한가."""
    keep = df[key].value_counts()
    keep = keep[keep >= 2].index
    sub = df[df[key].isin(keep)]
    if len(sub) < 30 or sub[key].nunique() < 2:
        return float("nan")
    grand = sub[col].mean()
    g = sub.groupby(key)[col].agg(["mean", "size"])
    ms_b = (g["size"] * (g["mean"] - grand) ** 2).sum() / max(len(g) - 1, 1)
    within = sub.groupby(key)[col].transform("mean")
    ms_w = ((sub[col] - within) ** 2).sum() / max(len(sub) - len(g), 1)
    k = g["size"].mean()
    var_b = (ms_b - ms_w) / k
    return float(var_b / (var_b + ms_w)) if (var_b + ms_w) > 0 else 0.0


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def prune(df, col, mu, mr):
    d = df.dropna(subset=[col, "user_id", "recipe_id"]).copy()
    for _ in range(10):
        n0 = len(d)
        d = d[d.groupby("user_id")[col].transform("size") >= mu]
        d = d[d.groupby("recipe_id")[col].transform("size") >= mr]
        if len(d) == n0:
            break
    return d


LAMS = [0.3, 0.5, 1, 2, 3, 5, 8, 12, 20, 40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/labeled_rule.csv")
    ap.add_argument("--min-user", type=int, default=3)
    ap.add_argument("--min-recipe", type=int, default=2)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    out, table = [], []

    out.append("── 라벨 분포 ──────────────────────────────────────────")
    out.append(f"{'속성':<14}{'건수':>9}  분포(-2 -1 0 +1 +2)          최빈")
    for k in C.KEYS:
        if k not in df.columns:
            continue
        v = df[k].dropna()
        if len(v) == 0:
            out.append(f"{C.ko(k):<14}{0:>9}")
            continue
        pct = [(v == s).sum() / len(v) * 100 for s in [-2, -1, 0, 1, 2]]
        flag = "  ← 쏠림" if max(pct) > 60 else ""
        out.append(f"{C.ko(k):<14}{len(v):>9,}  "
                   + " ".join(f"{p:5.1f}" for p in pct) + f"   {max(pct):5.1f}%{flag}")

    out.append("")
    out.append("── 속성별 진단 ────────────────────────────────────────")
    out.append(f"{'속성':<14}{'리뷰':>8}{'ICC레시피':>11}{'ICC리뷰어':>11}"
               f"{'최적lam':>9}{'최선RMSE':>10}{'기준선':>9}  판정")

    for k in C.KEYS:
        if k not in df.columns:
            continue
        d = prune(df, k, args.min_user, args.min_recipe)
        if len(d) < 200:
            out.append(f"{C.ko(k):<14}{len(d):>8,}{'':>11}{'':>11}"
                       f"{'':>9}{'':>10}{'':>9}  데이터 부족")
            table.append({"key": k, "ko": C.ko(k), "icc_r": np.nan,
                          "icc_u": np.nan, "win": None})
            continue

        icc_r = icc(d, "recipe_id", k)
        icc_u = icc(d, "user_id", k)

        rng = np.random.default_rng(42)
        te = rng.random(len(d)) < 0.2
        train, test = d[~te], d[te]
        base = rmse(test[k], np.full(len(test), train[k].mean()))

        best, best_lam, curve = np.inf, None, []
        mu = float(train[k].mean())          # 03 과 같이 전체 평균을 따로 둔다
        for lam in LAMS:
            u, r, s, t = als(train.assign(**{k: train[k] - mu}), k, lam=lam)
            m = test[test.user_id.isin(u) & test.recipe_id.isin(r)]
            if len(m) < 30:
                curve.append(np.nan); continue
            su = m["recipe_id"].map(r).map(lambda j: s[j]).to_numpy()
            tu = m["user_id"].map(u).map(lambda j: t[j]).to_numpy()
            v = rmse(m[k].to_numpy(float), mu + su - tu)
            curve.append(v)
            if v < best:
                best, best_lam = v, lam

        win = best < base
        out.append(f"{C.ko(k):<14}{len(d):>8,}{icc_r:>11.4f}{icc_u:>11.4f}"
                   f"{str(best_lam):>9}{best:>10.3f}{base:>9.3f}  "
                   + ("기준선 상회" if win else "기준선 미달"))
        table.append({"key": k, "ko": C.ko(k), "icc_r": icc_r,
                      "icc_u": icc_u, "win": win})

        if any(v == v for v in curve):
            plt.figure(figsize=(6, 3.6))
            plt.plot(LAMS, curve, "o-", color="#B0301C", label="recipe - user")
            plt.axhline(base, ls="--", color="#7FA86A", label="global mean")
            plt.xscale("log"); plt.xlabel("lam"); plt.ylabel("RMSE")
            plt.title(k); plt.legend(fontsize=8); plt.tight_layout()
            plt.savefig(f"out/fig_lam_{k}.png", dpi=140); plt.close()

    out.append("")
    wins = [t for t in table if t["win"]]
    out.append(f"기준선을 넘은 속성: {len(wins)} / {len(table)}")
    if wins:
        out.append("  " + ", ".join(t["ko"] for t in wins))
    out.append("")
    out.append("해석 안내")
    out.append("  ICC레시피가 0.05 미만  → 라벨이 잡음. 추출을 고칠 것")
    out.append("  ICC는 높은데 기준선 미달 → 신호는 있으나 관측 부족. 데이터를 늘릴 것")

    txt = "\n".join(out)
    print(txt)
    with open("out/diagnose.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    t2 = pd.DataFrame(table).dropna(subset=["icc_r"])
    if len(t2):
        plt.figure(figsize=(9, 5))
        colors = ["#3F7F6B" if v >= 0.05 else "#B0301C" for v in t2["icc_r"]]
        plt.barh(t2["key"], t2["icc_r"], color=colors)
        plt.axvline(0.05, ls="--", color="#22201D", lw=1.5)
        plt.xlabel("ICC (recipe)   dashed line = signal threshold")
        plt.title("Which attributes carry recipe-level signal?")
        plt.tight_layout(); plt.savefig("out/fig_icc.png", dpi=150); plt.close()

    print("\n→ out/diagnose.txt, out/fig_icc.png, out/fig_lam_*.png")


if __name__ == "__main__":
    main()
