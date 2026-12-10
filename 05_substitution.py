"""
5단계: 대체 식재료가 실제로 통했는가.

앞의 속성들과 성격이 다르다. −2~+2 강도가 아니라 사건이다.
'무엇을 무엇으로 바꿨고, 결과가 어땠나'

세 가지를 본다.
  1. 대체 쌍별 성공률 — 버터를 오일로 바꾸면 통하는가
  2. 성공률의 신뢰구간 — 사례가 3건인 쌍과 300건인 쌍을 구분한다
  3. 리뷰어 낙관 편향 — 누구는 뭐든 "잘 됐다"고 쓴다.
     강도 축의 사용자 기준선과 같은 구조다.

출력
  out/substitution_pairs.csv   대체 쌍별 성공률   ★ 발표용 ★
  out/fig_substitution.png     상위 쌍 성공률 막대 ★ 발표용 ★
  out/substitution.txt

실행
  python 05_substitution.py --input out/labeled_rule.csv
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCORE = {"success": 1.0, "partial": 0.5, "fail": 0.0}


def wilson(k, n, z=1.96):
    """윌슨 신뢰구간. 사례가 적은 쌍을 과신하지 않기 위해 쓴다."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/labeled_rule.csv")
    ap.add_argument("--min-cases", type=int, default=5,
                    help="이 건수 미만인 대체 쌍은 표에서 제외")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    need = {"sub_outcome", "sub_from", "sub_to"}
    if not need.issubset(df.columns):
        print("!! 대체 식재료 컬럼이 없습니다. 02_label.py 를 먼저 돌리세요.")
        return

    d = df.dropna(subset=["sub_outcome"]).copy()
    npair = df["sub_to"].notna().sum()
    out = []
    out.append(f"대체 쌍을 인식한 리뷰     {npair:,} / {len(df):,}")
    out.append(f"  그중 결과까지 판정      {len(d):,}  "
               f"({len(d)/max(npair,1)*100:.1f}%)")
    out.append(f"  결과를 안 쓴 리뷰       {npair-len(d):,}  "
               "← 규칙 기반의 한계. LLM 추출로 회수할 대상")
    if len(d) == 0:
        print("\n".join(out)); return

    vc = d["sub_outcome"].value_counts()
    for k in ["success", "partial", "fail"]:
        n = int(vc.get(k, 0))
        out.append(f"  {k:<10}{n:>8,}  ({n/len(d)*100:5.1f}%)")
    out.append(f"\n전체 성공률(성공=1, 부분=0.5)  "
               f"{d['sub_outcome'].map(SCORE).mean():.3f}")

    # ── 1. 대체 쌍별 성공률 ──────────────────────────────────
    pair = d.dropna(subset=["sub_from", "sub_to"]).copy()
    out.append(f"\n무엇을 무엇으로 바꿨는지까지 잡힌 리뷰  {len(pair):,}")

    if len(pair):
        pair["score"] = pair["sub_outcome"].map(SCORE)
        g = pair.groupby(["sub_from", "sub_to"])["score"].agg(["mean", "size"])
        g = g[g["size"] >= args.min_cases].sort_values("mean", ascending=False)
        g = g.reset_index().rename(columns={"mean": "성공률", "size": "사례수"})

        lo, hi = [], []
        for _, r in g.iterrows():
            a, b = wilson(r["성공률"] * r["사례수"], r["사례수"])
            lo.append(round(a, 3)); hi.append(round(b, 3))
        g["하한"], g["상한"] = lo, hi
        g["성공률"] = g["성공률"].round(3)
        g.to_csv("out/substitution_pairs.csv", index=False, encoding="utf-8-sig")

        out.append(f"\n── 잘 통하는 대체 (사례 {args.min_cases}건 이상) ──")
        for _, r in g.head(12).iterrows():
            out.append(f"  {r['sub_from']:>16} → {r['sub_to']:<16} "
                       f"{r['성공률']:.2f}  [{r['하한']:.2f}, {r['상한']:.2f}]  "
                       f"n={int(r['사례수'])}")
        out.append("\n── 잘 안 통하는 대체 ──")
        for _, r in g.tail(8).iloc[::-1].iterrows():
            out.append(f"  {r['sub_from']:>16} → {r['sub_to']:<16} "
                       f"{r['성공률']:.2f}  [{r['하한']:.2f}, {r['상한']:.2f}]  "
                       f"n={int(r['사례수'])}")

        top = g.head(14)
        if len(top):
            plt.figure(figsize=(9, max(4, 0.42 * len(top))))
            labels = [f"{a} → {b}" for a, b in zip(top["sub_from"], top["sub_to"])]
            err = [top["성공률"] - top["하한"], top["상한"] - top["성공률"]]
            plt.barh(labels, top["성공률"], xerr=err,
                     color="#3F7F6B", ecolor="#A09889", capsize=3)
            plt.axvline(0.5, ls="--", color="#22201D", lw=1.2)
            plt.xlim(0, 1); plt.xlabel("success rate (95% CI)")
            plt.title("Which ingredient swaps actually work?")
            plt.gca().invert_yaxis(); plt.tight_layout()
            plt.savefig("out/fig_substitution.png", dpi=150); plt.close()

    # ── 2. 무엇이 자주 대체되는가 ────────────────────────────
    if len(pair):
        out.append("\n── 가장 자주 대체되는 재료 ──")
        for k, v in pair["sub_from"].value_counts().head(10).items():
            out.append(f"  {k:<20}{v:>6,}")

    # ── 3. 리뷰어 낙관 편향 ──────────────────────────────────
    d["score"] = d["sub_outcome"].map(SCORE)
    per_user = d.groupby("user_id")["score"].agg(["mean", "size"])
    per_user = per_user[per_user["size"] >= 3]
    out.append(f"\n── 리뷰어 낙관 편향 ──")
    out.append(f"  대체를 3번 이상 보고한 리뷰어  {len(per_user):,}명")
    if len(per_user) > 10:
        out.append(f"  평균 성공률 {per_user['mean'].mean():.3f} "
                   f"· 표준편차 {per_user['mean'].std():.3f}")
        out.append(f"  항상 성공했다고 쓰는 사람 {(per_user['mean'] == 1).sum():,}명, "
                   f"절반 이하 {(per_user['mean'] <= 0.5).sum():,}명")
        out.append("  → 표준편차가 크면, 성공률도 리뷰어 보정이 필요하다는 뜻")

        plt.figure(figsize=(6, 4))
        plt.hist(per_user["mean"], bins=20, color="#D99A1F")
        plt.xlabel("per-reviewer substitution success rate")
        plt.ylabel("reviewers")
        plt.title("Some reviewers say everything worked")
        plt.tight_layout()
        plt.savefig("out/fig_sub_bias.png", dpi=150); plt.close()

    txt = "\n".join(out)
    print(txt)
    with open("out/substitution.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n→ out/substitution_pairs.csv, out/fig_substitution.png")


if __name__ == "__main__":
    main()
