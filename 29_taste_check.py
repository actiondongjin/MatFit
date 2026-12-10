"""
29단계: 발표 전 반박 대비 점검 (12/7)

① '누가 먹나' 3등분 다시 하기
   25단계는 작성자 입맛 평균 점수로 전체 리뷰를 3등분했는데,
   다른 리뷰가 없는 작성자(소금 약 52%)는 값이 전부 '전체 평균'으로 같아서
   순서대로 아무 칸에나 나뉘어 들어갔음 → 3등분이 섞여 있었음.
   여기서는 '이력 없음'을 따로 빼고, 다른 리뷰가 1건 이상 / 3건 이상인 작성자만 3등분.
   각 칸에 건수 · 95% 신뢰구간 · 카이제곱 검정 p 값.
② '어떻게 줄였나' 방법별 비율의 신뢰도
   방법마다 건수 · 95% 신뢰구간 · 그 방법이 없는 리뷰와 비교한 p 값.
   (한 리뷰가 여러 방법에 동시에 해당할 수 있음 → 그 비율도 표시)

입력  out/tc_data_*.npz (UX · MX 가 있는 최신 14단계 결과)
출력  out/taste_check.txt
실행  python 29_taste_check.py   (몇 초)
"""

import os

import numpy as np
from scipy.stats import chi2_contingency

os.chdir(os.path.dirname(os.path.abspath(__file__)))
out = []


def say(s=""):
    print(s, flush=True); out.append(str(s))


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n * 100:4.0f}% [{lo * 100:.0f}–{hi * 100:.0f}]" if n else "   -   "


def pval(table):
    t = np.array(table)
    t = t[:, t.sum(0) > 0]
    if t.shape[1] < 2 or (t.sum(1) == 0).any():
        return np.nan
    return chi2_contingency(t)[1]


for mod in ["salt_down", "sugar_down", "fat_down"]:
    f = f"out/tc_data_{mod}.npz"
    if not os.path.exists(f):
        continue
    z = np.load(f, allow_pickle=True)
    if "UX" not in z.files:
        raise SystemExit("npz 에 UX 가 없습니다. 최신 14_taste_change.py 를 먼저 돌리세요.")
    ko, lo_w, hi_w = [str(s) for s in z["info"]]
    y = z["y"].astype(int); UX = z["UX"].astype(float); MX = z["MX"].astype(float)
    mxn = [str(s).split(":")[1] for s in z["mx_names"]]
    n_hist = np.round(np.expm1(UX[:, 3])).astype(int)       # 이 맛 축의 '다른' 리뷰 수
    say("═" * 90)
    say(f"{ko} · n = {len(y):,} · 전체 {hi_w} {(y == 1).mean() * 100:.0f}% · {lo_w} {(y == -1).mean() * 100:.0f}%")
    say("═" * 90)

    # ① 작성자 3등분
    say("① 누가 먹나 — '이력 없음' 분리 후 3등분 (작성자의 다른 리뷰들의 이 맛 평균 점수 기준)")
    for min_n in [1, 3]:
        has = n_hist >= min_n
        groups = [("이력 없음(0건)", n_hist == 0)]
        if has.sum() >= 30:
            cut = np.quantile(UX[has, 0], [1 / 3, 2 / 3])
            g = np.digitize(UX[:, 0], cut)
            groups += [(f"평소 부족 쪽", has & (g == 0)), ("중간", has & (g == 1)), ("평소 과함 쪽", has & (g == 2))]
        say(f"  [다른 리뷰 {min_n}건 이상인 작성자의 리뷰 {has.sum():,}건 = {has.mean() * 100:.0f}%]"
            + ("" if min_n == 1 else f"  · 1~2건인 {((n_hist >= 1) & (n_hist < 3)).sum():,}건은 이 표에서 빠짐"))
        say(f"    {'그룹':<16}{'건수':>6}   {hi_w + ' [95% CI]':<22}{lo_w + ' [95% CI]':<22}")
        tab = []
        for name, m in groups:
            k_hi, k_lo, n_ = int((y[m] == 1).sum()), int((y[m] == -1).sum()), int(m.sum())
            say(f"    {name:<16}{n_:>6}   {fmt(k_hi, n_):<22}{fmt(k_lo, n_):<22}")
            if name != "이력 없음(0건)":
                tab.append([k_hi, n_ - k_hi])
        if len(tab) == 3:
            say(f"    → 3등분 사이 '{hi_w}' 비율 차이 카이제곱 p = {pval(tab):.3f}  (0.05 미만이면 우연으로 보기 어려움)")
            tab_lo = [[int((y[m] == -1).sum()), int(m.sum()) - int((y[m] == -1).sum())] for name, m in groups[1:]]
            say(f"    → 3등분 사이 '{lo_w}' 비율 차이 카이제곱 p = {pval(tab_lo):.3f}")

    # ② 방법별
    say("")
    say(f"② 어떻게 줄였나 — 방법별 '{hi_w}' 비율 (그 방법이 없는 리뷰와 비교)")
    say(f"    {'방법':<16}{'건수':>6}   {'있을 때 [95% CI]':<20}{'없을 때':>8}{'p':>8}")
    for j, n in enumerate(mxn):
        on = MX[:, j] > 0
        if on.sum() < 20:
            continue
        k1, n1 = int((y[on] == 1).sum()), int(on.sum()); k0, n0 = int((y[~on] == 1).sum()), int((~on).sum())
        p = pval([[k1, n1 - k1], [k0, n0 - k0]])
        say(f"    {n:<16}{n1:>6}   {fmt(k1, n1):<20}{k0 / n0 * 100:>7.0f}%{p:>8.3f}{'  *' if p < 0.05 else ''}")
    multi = (MX[:, :5].sum(1) + MX[:, 5]) >= 2
    say(f"    (방법이 2개 이상 겹친 리뷰 {multi.mean() * 100:.0f}% · 하나도 없는 리뷰 {(MX.sum(1) == 0).mean() * 100:.0f}%) · * = p < 0.05")
    say("")

open("out/taste_check.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("→ out/taste_check.txt")