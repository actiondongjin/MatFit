"""
21단계: 맛 변화 예측 보완 — 하이퍼파라미터 튜닝 · 다른 모델 비교 · 계수 해석

14단계는 다항 로지스틱 회귀의 규제 세기를 1.0으로 고정했다(튜닝 없음).
여기서는 같은 데이터 · 같은 평가 방식으로 아래를 비교한다.

  모델                         튜닝하는 값 (교차검증 안에서 고름)
  ① 다수 클래스                 -
  ② 다항 로지스틱 (14단계 그대로)  없음 (규제 l2 = 1.0 고정)
  ③ 다항 로지스틱 + 튜닝          규제 세기 C
  ④ 순서형 로지스틱 + 튜닝        규제 세기 (부족 < 적당 < 과함 순서를 쓰는 모델)
  ⑤ 그래디언트 부스팅 + 튜닝       학습률 · 트리 깊이 · 반복 수

평가: 중첩 교차검증 (nested CV)
  바깥 5겹 (레시피 단위로 나눔) → 성능 보고
  안쪽 3겹 (바깥 학습 부분 안에서만) → 하이퍼파라미터 선택
  → 평가용 데이터를 튜닝에 쓰지 않으므로 점수가 부풀지 않는다.
  지표: macro-F1 (세 갈래 F1 평균, 무작위 ≈ 0.33) · 정확도
  세 모델 모두 클래스 가중치(적은 클래스에 더 큰 가중치)를 똑같이 준다.

해석: 순서형 로지스틱 계수 (특징을 표준화했으므로 '1 표준편차 늘 때' 기준)
  + 쪽 = 과함(여전히 짜다 · 여전히 달다 · 퍽퍽하다) 쪽으로 민다
  − 쪽 = 부족(싱겁다 · 덜 달다 · 질척하다) 쪽으로 민다

입력  out/tc_data_*.npz  (python 14_taste_change.py 를 한 번 돌리면 생김)
출력  out/taste_tune.txt       ★ 요약 (이 파일을 보내주면 됨)
      out/taste_tune_eval.csv  모델별 · 겹별 성능
      out/taste_tune_coef.csv  순서형 로지스틱 계수 (전체 특징)
      out/fig_taste_tune.png   모델별 macro-F1 비교

실행  python 21_taste_tune.py            (몇 분)
      python 21_taste_tune.py --quick    (빠르게 확인용, 후보 수를 줄임)
"""

import argparse
import glob
import itertools
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
CLASSES = np.array([-1, 0, 1])


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def class_weights(y):
    """적은 클래스에 더 큰 가중치 (세 클래스를 같은 비중으로)."""
    w = {c: len(y) / (len(CLASSES) * max((y == c).sum(), 1)) for c in CLASSES}
    return np.array([w[v] for v in y])


def macro_f1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


# ── 순서형 로지스틱 (비례 오즈 모형) ─────────────────────────────────────────
# P(y ≤ k) = σ(θ_k − xβ),  k = 부족 | 적당 경계, 적당 | 과함 경계
class Ordinal:
    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, y, sw=None):
        n, d = X.shape
        k = np.searchsorted(CLASSES, y)            # 0, 1, 2
        sw = np.ones(n) if sw is None else sw

        def unpack(w):
            b, t0, dl = w[:d], w[d], w[d + 1]
            return b, np.array([t0, t0 + np.exp(dl)]), np.exp(dl)

        def f(w):
            b, th, edl = unpack(w)
            eta = X @ b
            up = np.where(k == 2, np.inf, th[np.minimum(k, 1)])
            lo = np.where(k == 0, -np.inf, th[np.maximum(k - 1, 0)])
            Fu, Fl = expit(up - eta), expit(lo - eta)
            p = np.clip(Fu - Fl, 1e-12, None)
            fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
            loss = -(sw * np.log(p)).sum() / n + 0.5 * self.l2 / n * (b ** 2).sum()
            g_eta = (fu - fl) / p                    # d(−log p)/dη
            gb = X.T @ (sw * g_eta) / n + self.l2 / n * b
            g_up, g_lo = -fu / p, fl / p             # d(−log p)/dθ
            gt = np.zeros(2)
            for j in (0, 1):
                gt[j] = ((sw * g_up)[k == j].sum() + (sw * g_lo)[k == j + 1].sum()) / n
            return loss, np.r_[gb, gt[0] + gt[1], gt[1] * edl]

        w0 = np.r_[np.zeros(d), -1.0, np.log(2.0)]
        r = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.coef_, self.th_, _ = unpack(r.x)
        return self

    def predict_proba(self, X):
        eta = X @ self.coef_
        c = expit(self.th_[None, :] - eta[:, None])
        return np.c_[c[:, 0], c[:, 1] - c[:, 0], 1 - c[:, 1]]

    def predict(self, X):
        return CLASSES[self.predict_proba(X).argmax(1)]


# ── 14단계와 같은 다항 로지스틱 (l2 고정) ───────────────────────────────────
class SoftmaxFixed:
    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, y, sw=None):
        n, d = X.shape
        Y = (y[:, None] == CLASSES[None, :]).astype(float)
        sw = np.ones(n) if sw is None else sw

        def f(w):
            W = w.reshape(d + 1, 3)
            Z = X @ W[1:] + W[0]
            Z -= Z.max(1, keepdims=True)
            P = np.exp(Z); P /= P.sum(1, keepdims=True)
            loss = -(sw * np.log((P * Y).sum(1) + 1e-12)).sum() / n + 0.5 * self.l2 / n * (W[1:] ** 2).sum()
            G = (P - Y) * sw[:, None] / n
            return loss, np.vstack([G.sum(0), X.T @ G + self.l2 / n * W[1:]]).ravel()

        self.W = minimize(f, np.zeros((d + 1) * 3), jac=True, method="L-BFGS-B",
                          options={"maxiter": 500}).x.reshape(d + 1, 3)
        return self

    def predict(self, X):
        return CLASSES[(X @ self.W[1:] + self.W[0]).argmax(1)]


def make(name, hp):
    if name == "다항 로지스틱 (튜닝 없음)":
        return SoftmaxFixed(1.0)
    if name == "다항 로지스틱 + 튜닝":
        return LogisticRegression(C=hp["C"], max_iter=2000)
    if name == "순서형 로지스틱 + 튜닝":
        return Ordinal(l2=hp["l2"])
    if name == "그래디언트 부스팅 + 튜닝":
        return HistGradientBoostingClassifier(learning_rate=hp["lr"], max_depth=hp["depth"],
                                              max_iter=hp["iter"], l2_regularization=1.0, random_state=0)


def fit_pred(name, hp, Xtr, ytr, Xte):
    m = make(name, hp)
    m.fit(Xtr, ytr, sample_weight=class_weights(ytr)) if isinstance(m, (LogisticRegression, HistGradientBoostingClassifier)) \
        else m.fit(Xtr, ytr, sw=class_weights(ytr))
    return m.predict(Xte)


def standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    return (Xtr - mu) / sd, (Xte - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob("out/tc_data_*.npz"))
    if not files:
        raise SystemExit("out/tc_data_*.npz 가 없습니다. python 14_taste_change.py 를 먼저 한 번 돌리세요.")

    grids = {
        "다항 로지스틱 (튜닝 없음)": [{}],
        "다항 로지스틱 + 튜닝": [{"C": c} for c in ([0.01, 0.1, 1] if args.quick else [0.001, 0.01, 0.1, 1, 10, 100])],
        "순서형 로지스틱 + 튜닝": [{"l2": v} for v in ([1, 100] if args.quick else [0.1, 1, 10, 100, 1000])],
        "그래디언트 부스팅 + 튜닝": [dict(lr=a, depth=b, iter=c) for a, b, c in
                             itertools.product([0.05, 0.1] if not args.quick else [0.1],
                                               [2, 3] if not args.quick else [2],
                                               [100, 300] if not args.quick else [100])],
    }

    out, rows, coef_rows = [], [], []

    def say(s=""):
        print(s, flush=True)
        out.append(str(s))

    say("═" * 78)
    say("맛 변화 예측 보완 — 튜닝 · 모델 비교 · 계수 해석")
    say("═" * 78)
    say(f"평가: 중첩 교차검증 (바깥 {args.outer}겹 = 성능 보고 · 안쪽 {args.inner}겹 = 하이퍼파라미터 선택), "
        "레시피 단위로 나눔")
    say("지표: macro-F1 (부족 · 적당 · 과함 F1 평균, 무작위 ≈ 0.33) · 모든 모델 클래스 가중치 동일 적용")

    summary = []
    for fpath in files:
        z = np.load(fpath, allow_pickle=True)
        X, y, groups, names = z["X"].astype(float), z["y"].astype(int), z["groups"], list(z["names"])
        ko, lo_w, hi_w = [str(s) for s in z["info"]]
        say(f"\n── {ko} (표본 {len(y):,}건 · 레시피 {len(np.unique(groups)):,}개 · 특징 {X.shape[1]}개) ──")
        dist = [(y == c).mean() * 100 for c in CLASSES]
        say(f"  정답 분포  {lo_w} {dist[0]:.1f}% · 딱 적당 {dist[1]:.1f}% · {hi_w} {dist[2]:.1f}%")

        outer = GroupKFold(n_splits=args.outer)
        preds = {n: np.zeros(len(y), int) for n in ["다수 클래스"] + list(grids)}
        chosen = {n: [] for n in grids}
        for fo, (tr, te) in enumerate(outer.split(X, y, groups)):
            log(f"{ko}: 바깥 {fo + 1}/{args.outer}")
            Xtr, Xte = standardize(X[tr], X[te])
            ytr, gtr = y[tr], groups[tr]
            maj = CLASSES[np.argmax([(ytr == c).sum() for c in CLASSES])]
            preds["다수 클래스"][te] = maj
            inner = list(GroupKFold(n_splits=args.inner).split(Xtr, ytr, gtr))
            for name, grid in grids.items():
                if len(grid) == 1:
                    best = grid[0]
                else:
                    scores = []
                    for hp in grid:
                        s = []
                        for itr, iva in inner:
                            a, b = standardize(X[tr][itr], X[tr][iva])
                            s.append(macro_f1(ytr[iva], fit_pred(name, hp, a, ytr[itr], b)))
                        scores.append(np.mean(s))
                    best = grid[int(np.argmax(scores))]
                chosen[name].append(best)
                preds[name][te] = fit_pred(name, best, Xtr, ytr, Xte)
            for name, p in preds.items():
                rows.append({"바꾼 것": ko, "모델": name, "겹": fo + 1,
                             "macro_F1": macro_f1(y[te], p[te]), "정확도": accuracy_score(y[te], p[te])})

        say(f"  {'모델':<22}{'macro-F1':>10}{'정확도':>8}   {lo_w} / 적당 / {hi_w} F1    고른 값 (바깥 겹마다)")
        rng = np.random.default_rng(0)
        res = {}
        for name, p in preds.items():
            mf = macro_f1(y, p)
            fs = f1_score(y, p, labels=CLASSES, average=None, zero_division=0)
            # 레시피 단위 부트스트랩 95% 신뢰구간
            ug = np.unique(groups); idx_by = {g: np.where(groups == g)[0] for g in ug}
            bs = []
            for _ in range(200):
                ii = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))])
                bs.append(macro_f1(y[ii], p[ii]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[name] = (mf, lo, hi)
            hp = ""
            if name in chosen and chosen[name] and chosen[name][0]:
                hp = " · ".join(str(dict(sorted(h.items()))).replace("'", "") for h in chosen[name])
            say(f"  {name:<22}{mf:>7.3f} [{lo:.2f}–{hi:.2f}]{accuracy_score(y, p):>6.3f}   "
                f"{fs[0]:.2f} / {fs[1]:.2f} / {fs[2]:.2f}    {hp}")
        best_name = max((n for n in grids), key=lambda n: res[n][0])
        base = res["다항 로지스틱 (튜닝 없음)"][0]
        say(f"  → 가장 높은 모델: {best_name} ({res[best_name][0]:.3f}, 튜닝 전 대비 {res[best_name][0] - base:+.3f})")
        summary.append((ko, res))

        # ── 해석: 순서형 로지스틱을 전체 데이터로 (안쪽 교차검증으로 고른 값 중 가장 많이 나온 값) ──
        l2s = [h["l2"] for h in chosen["순서형 로지스틱 + 튜닝"]]
        l2 = max(set(l2s), key=l2s.count)
        Xs, _ = standardize(X, X)
        m = Ordinal(l2).fit(Xs, y, sw=class_weights(y))
        order = np.argsort(m.coef_)
        say(f"  계수 해석 (순서형 로지스틱, l2 = {l2}, 특징 1 표준편차 증가당 log-odds)")
        say(f"    {hi_w} 쪽으로 미는 특징: " + ", ".join(f"{names[i]} {m.coef_[i]:+.2f}" for i in order[::-1][:6]))
        say(f"    {lo_w} 쪽으로 미는 특징: " + ", ".join(f"{names[i]} {m.coef_[i]:+.2f}" for i in order[:6]))
        for i in order[::-1]:
            coef_rows.append({"바꾼 것": ko, "특징": names[i], "계수(+면 과함 쪽)": round(float(m.coef_[i]), 4),
                              "오즈비(1SD)": round(float(np.exp(m.coef_[i])), 3)})

    say("\n" + "─" * 78)
    say("요약 (macro-F1)")
    hdr = ["다수 클래스", "다항 로지스틱 (튜닝 없음)", "다항 로지스틱 + 튜닝", "순서형 로지스틱 + 튜닝", "그래디언트 부스팅 + 튜닝"]
    say("  " + f"{'':<10}" + "".join(f"{h[:10]:>12}" for h in ["다수", "튜닝 없음", "다항+튜닝", "순서형+튜닝", "부스팅+튜닝"]))
    for ko, res in summary:
        say("  " + f"{ko:<10}" + "".join(f"{res[h][0]:>12.3f}" for h in hdr))

    pd.DataFrame(rows).to_csv("out/taste_tune_eval.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coef_rows).to_csv("out/taste_tune_coef.csv", index=False, encoding="utf-8-sig")
    open("out/taste_tune.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for f in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
            if any(f in x.name for x in font_manager.fontManager.ttflist):
                plt.rcParams["font.family"] = f
                break
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(figsize=(9, 4))
        w = 0.16
        for j, h in enumerate(hdr):
            ax.bar(np.arange(len(summary)) + (j - 2) * w, [r[h][0] for _, r in summary], w, label=h)
        ax.axhline(1 / 3, ls="--", c="gray", lw=1)
        ax.set_xticks(range(len(summary)), [s[0] for s in summary])
        ax.set_ylabel("macro-F1")
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig("out/fig_taste_tune.png", dpi=150)
    except Exception as e:
        log(f"그림 생략: {e}")
    log("완료 → out/taste_tune.txt")


if __name__ == "__main__":
    main()