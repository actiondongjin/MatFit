"""
11단계: JAR 페널티 분석 (소비자 관능검사 표준 분석)

질문: "맛이 과하거나 부족하면 만족도가 얼마나 떨어지나?"

  JAR 점수(−2~+2)를 세 그룹으로 나눈다
      부족  −2 · −1
      딱 좋음  0
      과함  +1 · +2
  만족도 = 별점 (Food.com 의 0점은 '별점 없음'이라 제외)

  평균 감점(drop)   = 딱 좋음 그룹 평균 별점 − 부족(또는 과함) 그룹 평균 별점
  가중 페널티       = 평균 감점 × 그 그룹 비율
  → 관행적으로 응답자 20% 이상이 몰린 그룹을 개선 우선순위로 본다.

레시피 보정판도 함께 낸다.
  보정 별점 = 별점 − 그 레시피의 평균 별점
  "원래 맛없는 레시피라서 '너무 짜다'가 나왔다"는 반론을 막는다.

출력
  out/penalty.csv        축 × 방향별 비율·평균 감점·가중 페널티   ★ 발표용 ★
  out/penalty.txt
  out/fig_penalty.png    페널티 플롯 (x=비율, y=평균 감점)          ★ 발표용 ★

실행
  python 11_penalty.py --input out/labeled_rule.csv
  python 11_penalty.py --input out/labeled_model.csv     (학습 모델 라벨로)
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import jar as J

MIN_GROUP = 30          # 그룹당 최소 리뷰 수. 미만이면 평균을 믿기 어려워 계산하지 않는다
PRIORITY_PCT = 20.0     # 이 비율 이상 몰린 그룹을 개선 우선순위로 표시


def diff_ci(a, b):
    """두 평균 차이(a − b)와 95% 신뢰구간 (Welch 근사)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d - 1.96 * se, d + 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/labeled_rule.csv")
    ap.add_argument("--interactions", default="data/RAW_interactions.csv",
                    help="레시피 평균 별점 계산용. 없으면 입력 파일 안에서 계산")
    args = ap.parse_args()

    df = pd.read_csv(args.input, usecols=lambda c: c in ["recipe_id", "rating"] + C.KEYS)
    df = df[df["rating"] > 0].copy()

    # 레시피 평균 별점 (보정판용)
    if os.path.exists(args.interactions):
        allr = pd.read_csv(args.interactions, usecols=["recipe_id", "rating"])
        allr = allr[allr["rating"] > 0]
        rmean = allr.groupby("recipe_id")["rating"].mean()
        src = "전체 리뷰"
    else:
        rmean = df.groupby("recipe_id")["rating"].mean()
        src = "입력 파일"
    df["adj"] = df["rating"] - df["recipe_id"].map(rmean)

    rows, out = [], []
    out.append(f"입력 {args.input} · 별점 있는 리뷰 {len(df):,} · 레시피 평균 별점 기준: {src}")
    out.append(f"그룹당 최소 {MIN_GROUP}건 · 우선순위 기준 비율 {PRIORITY_PCT:.0f}%\n")
    out.append(f"{'축':<10}{'방향':<8}{'비율':>7}{'감점':>8}{'95% CI':>18}"
               f"{'보정감점':>9}{'가중':>7}   판정")

    for k in C.KEYS:
        if k not in df.columns:
            continue
        d = df.dropna(subset=[k]).copy()
        d["g"] = d[k].map(J.group_of)
        n = len(d)
        base = d[d["g"] == "jar"]
        if len(base) < MIN_GROUP:
            out.append(f"{C.ko(k):<10}{'—':<8}  '딱 좋음' 리뷰 {len(base)}건 → 계산 불가 "
                       f"(라벨이 0을 거의 안 줌)")
            rows.append({"key": k, "축": C.ko(k), "방향": "—", "리뷰": n,
                         "딱좋음수": len(base), "상태": "딱 좋음 부족"})
            continue
        for g in ("low", "high"):
            grp = d[d["g"] == g]
            pct = len(grp) / n * 100
            if len(grp) < MIN_GROUP:
                rows.append({"key": k, "축": C.ko(k), "방향": J.GROUPS[g], "리뷰": n,
                             "비율%": round(pct, 1), "그룹수": len(grp), "상태": "그룹 부족"})
                continue
            drop, lo, hi = diff_ci(base["rating"], grp["rating"])
            adrop, _, _ = diff_ci(base["adj"].dropna(), grp["adj"].dropna())
            weighted = drop * pct / 100
            sig = lo > 0
            verdict = ("개선 우선순위" if sig and pct >= PRIORITY_PCT
                       else "감점 있음" if sig else "유의하지 않음")
            rows.append({"key": k, "축": C.ko(k), "방향": J.GROUPS[g], "리뷰": n,
                         "비율%": round(pct, 1), "그룹수": len(grp),
                         "평균감점": round(drop, 3), "하한": round(lo, 3), "상한": round(hi, 3),
                         "보정감점": round(adrop, 3), "가중페널티": round(weighted, 3),
                         "상태": verdict})
            out.append(f"{C.ko(k):<10}{('부족' if g == 'low' else '과함'):<8}{pct:>6.1f}%"
                       f"{drop:>+8.2f}   [{lo:+.2f}, {hi:+.2f}]{adrop:>+9.2f}{weighted:>7.2f}   {verdict}")

    res = pd.DataFrame(rows)
    res.to_csv("out/penalty.csv", index=False, encoding="utf-8-sig")

    out.append("")
    out.append("읽는 법")
    out.append("  감점      '딱 좋음'보다 별점이 몇 점 낮은가 (클수록 그 맛이 만족도에 중요)")
    out.append("  보정감점  레시피 자체의 평균 별점을 뺀 뒤의 감점 (레시피 품질 효과 제거)")
    out.append("  가중      감점 × 비율. 전체 만족도에 미치는 영향의 크기")
    txt = "\n".join(out)
    print(txt)
    with open("out/penalty.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    # ── 페널티 플롯 ───────────────────────────────────────────
    p = res.dropna(subset=["평균감점"]) if "평균감점" in res else pd.DataFrame()
    if len(p):
        plt.figure(figsize=(8, 5))
        for _, r in p.iterrows():
            low = r["방향"].startswith("부족")
            col = "#3F7F6B" if low else "#B0301C"
            plt.errorbar(r["비율%"], r["평균감점"],
                         yerr=[[r["평균감점"] - r["하한"]], [r["상한"] - r["평균감점"]]],
                         fmt="o", color=col, ecolor="#A09889", capsize=3, ms=8)
            plt.annotate(f"{r['key']} {'↓' if low else '↑'}", (r["비율%"], r["평균감점"]),
                         xytext=(6, 4), textcoords="offset points", fontsize=9)
        plt.axvline(PRIORITY_PCT, ls="--", color="#22201D", lw=1)
        plt.axhline(0, color="#22201D", lw=0.8)
        plt.xlabel("% of reviews in group  (dashed = 20% priority line)")
        plt.ylabel("mean rating drop vs 'just right'")
        plt.title("JAR penalty analysis   (green = too little, red = too much)")
        plt.tight_layout(); plt.savefig("out/fig_penalty.png", dpi=150); plt.close()

    print("\n→ out/penalty.csv, out/penalty.txt, out/fig_penalty.png")


if __name__ == "__main__":
    main()
