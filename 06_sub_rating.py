"""
6단계: 별점으로 본 대체 식재료의 효과

05 단계의 한계: 대체한 리뷰의 94%가 결과를 글로 쓰지 않는다.
그리고 글로 쓴 결과는 92%가 성공이다. 망한 사람은 대체 얘기 없이
별점만 낮게 주기 때문이다 (선택 편향).

별점은 모든 리뷰에 있다. 그래서 이렇게 본다.

    예상 별점   = 레시피 기본 별점 + 리뷰어 평소 후한 정도
    대체 효과   = 실제 별점 − 예상 별점

  레시피 기본 별점    그 레시피에서 대체하지 않은 리뷰들의 평균
  리뷰어 후한 정도    그 사람이 대체 없이 쓴 다른 리뷰에서, 레시피 기본보다
                      평소 얼마나 높게 주는지 (적은 관측은 0 쪽으로 축소)

레시피 품질과 리뷰어 성향이 모두 빠지므로, 남은 차이가 대체의 효과다.
강도 축에서 리뷰어 기준선을 뺀 것과 같은 논리다.

출력
  out/sub_rating_pairs.csv         대체 쌍별 별점 효과     ★ 발표용 ★
  out/fig_sub_rating.png           쌍별 효과와 신뢰구간     ★ 발표용 ★
  out/fig_sub_outcome_check.png    글로 쓴 결과별 별점 효과 ★ 발표용 ★
  out/sub_rating.txt

실행
  python 06_sub_rating.py --input out/labeled_rule.csv
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTCOME_KO = {"success": "성공이라 씀", "partial": "애매하다 씀",
              "fail": "실패라 씀", "none": "결과 안 씀"}


def ci(x):
    """평균의 95% 신뢰구간 (정규근사)."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="out/labeled_rule.csv")
    ap.add_argument("--interactions", default="data/RAW_interactions.csv")
    ap.add_argument("--min-base", type=int, default=3,
                    help="레시피 기본 별점을 계산할 최소 비대체 리뷰 수")
    ap.add_argument("--shrink", type=float, default=5.0,
                    help="리뷰어 후한 정도를 0 쪽으로 당기는 강도")
    ap.add_argument("--min-cases", type=int, default=10)
    args = ap.parse_args()

    lab = pd.read_csv(args.input, usecols=["user_id", "recipe_id", "rating",
                                           "sub_from", "sub_to", "sub_outcome"])
    subs = lab.dropna(subset=["sub_to"]).copy()

    print("[1/4] 전체 별점 로딩 (대체 여부와 무관한 모든 리뷰)...")
    allr = pd.read_csv(args.interactions, usecols=["user_id", "recipe_id", "rating"])
    # Food.com 에서 0점은 '별점 없이 글만 남김'이다. 점수로 쓰면 안 된다.
    allr = allr[allr["rating"] > 0]
    subs = subs[subs["rating"] > 0]

    key = ["user_id", "recipe_id"]
    sub_keys = set(map(tuple, subs[key].to_numpy()))
    is_sub = pd.Series([k in sub_keys for k in map(tuple, allr[key].to_numpy())],
                       index=allr.index)
    base = allr[~is_sub]
    print(f"      별점 있는 리뷰 {len(allr):,} · 대체 {len(subs):,} · 비대체 {len(base):,}")

    print("[2/4] 레시피 기본 별점...")
    rb = base.groupby("recipe_id")["rating"].agg(["mean", "size"])
    rb = rb[rb["size"] >= args.min_base]["mean"]

    print("[3/4] 리뷰어 후한 정도...")
    b2 = base[base["recipe_id"].isin(rb.index)].copy()
    b2["dev"] = b2["rating"] - b2["recipe_id"].map(rb)
    g = b2.groupby("user_id")["dev"].agg(["sum", "size"])
    user_off = g["sum"] / (g["size"] + args.shrink)

    print("[4/4] 대체 효과 계산...")
    s = subs[subs["recipe_id"].isin(rb.index)].copy()
    s["expected"] = s["recipe_id"].map(rb) + s["user_id"].map(user_off).fillna(0.0)
    s["effect"] = s["rating"] - s["expected"]
    s["outcome"] = s["sub_outcome"].fillna("none")

    # 비교 기준: 대체하지 않은 리뷰의 효과 분포 (같은 방식으로 계산)
    ctrl = b2.copy()
    ctrl["expected"] = ctrl["recipe_id"].map(rb) + ctrl["user_id"].map(user_off).fillna(0.0)
    ctrl_eff = (ctrl["rating"] - ctrl["expected"]).mean()

    out = []
    out.append(f"분석 가능한 대체 리뷰   {len(s):,}  (레시피 기본 별점이 있는 것만)")
    lo, hi = ci(s["effect"])
    out.append(f"대체 리뷰의 평균 효과   {s['effect'].mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    out.append(f"비대체 리뷰의 평균      {ctrl_eff:+.3f}   ← 비교 기준. 0 근처여야 정상")
    out.append("  (효과가 음수면 대체한 사람이 예상보다 별점을 낮게 줬다는 뜻)")

    # ── 선택 편향 확인: 글로 쓴 결과별 별점 효과 ──────────────
    out.append("\n── 글로 쓴 결과와 별점이 일치하는가 ──")
    rows = []
    for k in ["success", "partial", "fail", "none"]:
        x = s.loc[s["outcome"] == k, "effect"]
        if len(x) == 0:
            continue
        a, b = ci(x)
        rows.append((k, x.mean(), a, b, len(x)))
        out.append(f"  {OUTCOME_KO[k]:<10}{x.mean():+.3f}  [{a:+.3f}, {b:+.3f}]  n={len(x):,}")
    out.append("  → '실패라 씀'이 가장 낮으면 별점이 결과를 제대로 반영한다는 증거")
    out.append("  → '결과 안 씀'이 '성공이라 씀'보다 낮으면, 말하지 않은 실패가 있다는 증거")

    # ── 대체 쌍별 효과 ────────────────────────────────────────
    pr = (s.groupby(["sub_from", "sub_to"])["effect"]
          .agg(["mean", "size", "std"]).reset_index())
    pr = pr[pr["size"] >= args.min_cases].copy()
    pr["half"] = 1.96 * pr["std"] / np.sqrt(pr["size"])
    pr["하한"] = pr["mean"] - pr["half"]
    pr["상한"] = pr["mean"] + pr["half"]
    # 글로 쓴 성공률도 같이 붙여서 두 신호를 나란히 본다
    txt = s[s["outcome"] != "none"].copy()
    txt["ok"] = txt["outcome"].map({"success": 1.0, "partial": 0.5, "fail": 0.0})
    tr = txt.groupby(["sub_from", "sub_to"])["ok"].agg(["mean", "size"]).reset_index()
    tr.columns = ["sub_from", "sub_to", "글성공률", "글판정수"]
    pr = pr.merge(tr, on=["sub_from", "sub_to"], how="left")
    pr = pr.rename(columns={"mean": "별점효과", "size": "사례수"})
    pr = pr.drop(columns=["std", "half"]).sort_values("별점효과")
    for c in ["별점효과", "하한", "상한", "글성공률"]:
        pr[c] = pr[c].round(3)
    pr.to_csv("out/sub_rating_pairs.csv", index=False, encoding="utf-8-sig")

    out.append(f"\n── 별점을 가장 많이 깎는 대체 (사례 {args.min_cases}건 이상) ──")
    for _, r in pr.head(10).iterrows():
        extra = (f"  글성공률 {r['글성공률']:.2f}(n={int(r['글판정수'])})"
                 if pd.notna(r["글성공률"]) else "  글 판정 없음")
        out.append(f"  {r['sub_from']:>16} → {r['sub_to']:<16}{r['별점효과']:+.3f}  "
                   f"[{r['하한']:+.2f}, {r['상한']:+.2f}]  n={int(r['사례수'])}{extra}")
    out.append("\n── 별점 손해가 가장 적은 대체 ──")
    for _, r in pr.tail(10).iloc[::-1].iterrows():
        out.append(f"  {r['sub_from']:>16} → {r['sub_to']:<16}{r['별점효과']:+.3f}  "
                   f"[{r['하한']:+.2f}, {r['상한']:+.2f}]  n={int(r['사례수'])}")

    txt_out = "\n".join(out)
    print("\n" + txt_out)
    with open("out/sub_rating.txt", "w", encoding="utf-8") as f:
        f.write(txt_out + "\n")

    # ── 그림 1: 결과 유형별 별점 효과 ─────────────────────────
    if rows:
        plt.figure(figsize=(7, 4))
        labels = {"success": "said success", "partial": "said partial",
                  "fail": "said fail", "none": "said nothing"}
        names = [labels[r[0]] for r in rows]
        means = [r[1] for r in rows]
        err = [[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]]
        colors = {"success": "#3F7F6B", "partial": "#D99A1F",
                  "fail": "#B0301C", "none": "#7A7168"}
        plt.bar(names, means, yerr=err, capsize=4,
                color=[colors[r[0]] for r in rows])
        plt.axhline(0, color="#22201D", lw=1)
        plt.ylabel("rating vs expected")
        plt.title("What reviewers wrote vs how they rated")
        plt.tight_layout(); plt.savefig("out/fig_sub_outcome_check.png", dpi=150)
        plt.close()

    # ── 그림 2: 쌍별 별점 효과 ────────────────────────────────
    show = pd.concat([pr.head(8), pr.tail(8)]).drop_duplicates()
    if len(show):
        plt.figure(figsize=(9, max(4, 0.4 * len(show))))
        lab_ = [f"{a} → {b}" for a, b in zip(show["sub_from"], show["sub_to"])]
        err = [show["별점효과"] - show["하한"], show["상한"] - show["별점효과"]]
        col = ["#B0301C" if v < 0 else "#3F7F6B" for v in show["별점효과"]]
        plt.barh(lab_, show["별점효과"], xerr=err, color=col,
                 ecolor="#A09889", capsize=3)
        plt.axvline(0, color="#22201D", lw=1)
        plt.xlabel("rating vs expected  (95% CI)")
        plt.title("Which swaps cost stars?")
        plt.gca().invert_yaxis(); plt.tight_layout()
        plt.savefig("out/fig_sub_rating.png", dpi=150); plt.close()

    print("\n→ out/sub_rating_pairs.csv, out/fig_sub_rating.png, "
          "out/fig_sub_outcome_check.png")


if __name__ == "__main__":
    main()
