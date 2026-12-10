"""
24단계: 맛 변화 예측 — 추가 실험 4가지 (22단계와 같은 평가: 레시피 단위 train 70 / validation 20 / test 10, test 를 바꿔 10번)

  ① 클래스별 임계값  드문 결과(퍽퍽 3.8% · 덜 달다 2.7%)를 거의 못 맞히는 문제.
                     validation 에서 부족 · 과함 쪽에 곱할 가중을 골라 예측 → test macro-F1 · 클래스별 F1 비교
  ② 학습 곡선        학습 데이터를 20 · 40 · 60 · 80 · 100% 로 늘리면 점수가 오르나 → “표본을 늘리면 나아지나?”
  ③ 확률 보정        부스팅도 보정(isotonic)하면 화면 확률 정확도(ECE)가 랜덤 포레스트만큼 좋아지나?
  ④ 특징 실험        (a) 재료 벡터 차원 0 · 2 · 4 · 8   (b) 특징 묶음을 하나씩 뺐을 때 점수가 얼마나 떨어지나

①②④ 는 웹에 쓰는 랜덤 포레스트(깊이 12 · 잎 최소 20 · 트리 300)로 고정.
③ 은 22단계에서 가장 많이 고른 하이퍼파라미터 조합을 모델마다 씀.

입력  out/tc_data_*.npz, out/taste_models_hp.csv (22단계)
출력  out/taste_extra.txt  ★ 요약 (이 파일을 보내주면 됨)
      out/fig_taste_learning.png  학습 곡선
실행  python 24_taste_extra.py          (10 ~ 20분)
      python 24_taste_extra.py --quick  (확인용, 회차 3번)
"""

import argparse
import glob
import itertools
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
CLASSES = np.array([-1, 0, 1])

import importlib.util as _u
_s = _u.spec_from_file_location("tm", "22_taste_models.py"); tm = _u.module_from_spec(_s); _s.loader.exec_module(tm)

RF_HP = dict(n_estimators=300, max_depth=12, min_samples_leaf=20)
W_GRID = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6]


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def mf1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def cf1(y, p):
    return f1_score(y, p, labels=CLASSES, average=None, zero_division=0)


def rf_proba(Xtr, ytr, Xte):
    k = np.searchsorted(CLASSES, ytr); present = np.unique(k)
    m = RandomForestClassifier(max_features="sqrt", n_jobs=-1, random_state=0, **RF_HP)
    m.fit(Xtr, np.searchsorted(present, k), sample_weight=tm.class_weights(ytr))
    P = np.zeros((len(Xte), 3)); P[:, present[np.asarray(m.classes_, int)]] = m.predict_proba(Xte)
    return P


def ece(P, y, bins=10):
    conf, correct = P.max(1), (CLASSES[P.argmax(1)] == y).astype(float)
    e = 0.0
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def prior_fix(P, prior):
    Q = P * prior
    return Q / Q.sum(1, keepdims=True)


def best_hp(ko, name):
    G = tm.grids(False)[name]
    try:
        h = pd.read_csv("out/taste_models_hp.csv")
        h = h[(h["바꾼 것"] == ko) & (h["모델"] == name)]
        keys = list(G[0])
        combo = h[keys].astype(str).agg("|".join, axis=1).mode()[0].split("|")
        hp = {}
        for k, v in zip(keys, combo):
            hp[k] = None if v in ("nan", "None", "") else (int(float(v)) if k in ("depth", "iter", "n", "leaves", "leaf") else float(v))
        return hp
    except Exception:
        return G[len(G) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    folds = 3 if args.quick else 10
    out = []

    def say(s=""):
        print(s, flush=True); out.append(str(s))

    say("═" * 84)
    say("맛 변화 예측 — 추가 실험 (랜덤 포레스트 기준, 22단계와 같은 평가 · test 10번)")
    say("═" * 84)
    curves = {}
    for fpath in sorted(glob.glob("out/tc_data_*.npz")):
        z = np.load(fpath, allow_pickle=True)
        X = np.nan_to_num(z["X"].astype(float)); y = z["y"].astype(int); g = z["groups"]
        names = [str(s) for s in z["names"]]
        ko, lo_w, hi_w = [str(s) for s in z["info"]]
        say(f"\n── {ko} (표본 {len(y):,}건) ──")
        grp = {"원래 맛": [j for j, n in enumerate(names) if n.startswith("원래") or n.startswith("리뷰 수")],
               "영양": [j for j, n in enumerate(names) if n.endswith("%DV") or n in ("칼로리", "재료 수")],
               "재료 유무": [j for j, n in enumerate(names) if n.startswith("재료:")],
               "재료 벡터": [j for j, n in enumerate(names) if n.startswith("재료벡터")]}
        vec = grp["재료 벡터"]
        allj = np.arange(X.shape[1])
        fracs = [0.2, 0.4, 0.6, 0.8, 1.0]
        vdims = [0, 2, 4, 8]
        boost = [n for n in ("그래디언트 부스팅", "XGBoost", "LightGBM") if n in tm.grids(False)]
        hps = {n: best_hp(ko, n) for n in boost}

        P_base = np.zeros((len(y), 3)); P_thr = np.zeros(len(y), int); chosen_w = []
        P_lc = {f: np.zeros((len(y), 3)) for f in fracs}
        P_vd = {d: np.zeros((len(y), 3)) for d in vdims}
        P_ab = {k: np.zeros((len(y), 3)) for k in grp}
        cal = {n: [np.zeros((len(y), 3)), np.zeros((len(y), 3))] for n in boost + ["랜덤 포레스트"]}

        for fo, (dev, te) in enumerate(GroupKFold(n_splits=folds).split(X, y, g)):
            log(f"{ko}: 회차 {fo + 1}/{folds}")
            tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=2 / 9, random_state=fo).split(X[dev], y[dev], g[dev]))
            tr, va = dev[tr_i], dev[va_i]

            # ① 임계값: validation 에서 부족 · 과함 쪽 가중 선택 → train+validation 재학습 → test
            Pv = rf_proba(X[tr], y[tr], X[va])
            best, bw = -1, (1, 1)
            for wl, wh in itertools.product(W_GRID, W_GRID):
                s = mf1(y[va], CLASSES[(Pv * np.array([wl, 1, wh])).argmax(1)])
                if s > best + 1e-9:
                    best, bw = s, (wl, wh)
            chosen_w.append(bw)
            Pt = rf_proba(X[dev], y[dev], X[te])
            P_base[te] = Pt
            P_thr[te] = CLASSES[(Pt * np.array([bw[0], 1, bw[1]])).argmax(1)]

            # ② 학습 곡선: train+validation 중 레시피 기준 일부만 써서 학습
            ug = np.unique(g[dev]); rng = np.random.default_rng(fo)
            perm = rng.permutation(ug)
            for f in fracs:
                keep = set(perm[: max(1, int(round(len(ug) * f)))])
                sub = dev[np.isin(g[dev], list(keep))]
                P_lc[f][te] = Pt if f == 1.0 else rf_proba(X[sub], y[sub], X[te])

            # ④-a 재료 벡터 차원 (SVD 축은 분산 큰 순서라 앞의 k개 = k차원)
            for d in vdims:
                cols = np.array([j for j in allj if j not in vec] + vec[:d])
                P_vd[d][te] = Pt if d == len(vec) else rf_proba(X[dev][:, cols], y[dev], X[te][:, cols])
            # ④-b 묶음 하나씩 빼기
            for k, js in grp.items():
                cols = np.array([j for j in allj if j not in js])
                P_ab[k][te] = rf_proba(X[dev][:, cols], y[dev], X[te][:, cols])

            # ③ 확률 보정: train 으로 학습 → validation 으로 클래스별 isotonic → test
            prior = np.array([(y[tr] == c).mean() for c in CLASSES])
            for n in boost + ["랜덤 포레스트"]:
                if n == "랜덤 포레스트":
                    Pva, Pte = rf_proba(X[tr], y[tr], X[va]), rf_proba(X[tr], y[tr], X[te])
                else:
                    Pva = tm.fit_proba(n, hps[n], X[tr], y[tr], X[va]); Pte = tm.fit_proba(n, hps[n], X[tr], y[tr], X[te])
                Pva, Pte = prior_fix(Pva, prior), prior_fix(Pte, prior)
                C = np.zeros_like(Pte)
                for c in range(3):
                    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                    iso.fit(Pva[:, c], (y[va] == CLASSES[c]).astype(float))
                    C[:, c] = iso.predict(Pte[:, c])
                C = C + 1e-6; C /= C.sum(1, keepdims=True)
                cal[n][0][te], cal[n][1][te] = Pte, C

        # ── 결과 ──
        pb = CLASSES[P_base.argmax(1)]
        f0, f1_ = cf1(y, pb), cf1(y, P_thr)
        say(f"  ① 클래스별 임계값 (랜덤 포레스트)")
        say(f"     {'':<14}{'macro-F1':>9}{lo_w[:6]:>9}{'적당':>7}{hi_w[:6]:>9}")
        say(f"     {'그대로 (argmax)':<14}{mf1(y, pb):>9.3f}{f0[0]:>9.2f}{f0[1]:>7.2f}{f0[2]:>9.2f}")
        say(f"     {'임계값 조정':<14}{mf1(y, P_thr):>9.3f}{f1_[0]:>9.2f}{f1_[1]:>7.2f}{f1_[2]:>9.2f}")
        wl, wh = np.median([w[0] for w in chosen_w]), np.median([w[1] for w in chosen_w])
        say(f"     고른 가중 (회차 중앙값): {lo_w} ×{wl:g} · {hi_w} ×{wh:g}")

        lc = [mf1(y, CLASSES[P_lc[f].argmax(1)]) for f in fracs]
        curves[ko] = lc
        say(f"  ② 학습 곡선 (학습 데이터 비율 → macro-F1): " + " · ".join(f"{int(f * 100)}% {v:.3f}" for f, v in zip(fracs, lc)))
        say(f"     60% → 100% 증가 {lc[-1] - lc[2]:+.3f}  ({'아직 오르는 중 → 표본 보강 효과 기대' if lc[-1] - lc[2] > 0.01 else '거의 평평 → 표본보다 특징 · 라벨 쪽이 병목'})")

        say(f"  ③ 확률 보정 (ECE, 작을수록 좋음 · train 70 학습 / validation 20 보정 / test 채점)")
        for n in boost + ["랜덤 포레스트"]:
            e0, e1 = ece(cal[n][0], y), ece(cal[n][1], y)
            say(f"     {n:<14} 보정 전 {e0:.3f} → 보정 후 {e1:.3f}")

        say(f"  ④-a 재료 벡터 차원 (macro-F1): " + " · ".join(f"{d}차원 {mf1(y, CLASSES[P_vd[d].argmax(1)]):.3f}" for d in vdims))
        base = mf1(y, pb)
        say(f"  ④-b 묶음 하나 빼기 (macro-F1, 기준 {base:.3f}): " +
            " · ".join(f"{k} 빼면 {mf1(y, CLASSES[P_ab[k].argmax(1)]):.3f} ({mf1(y, CLASSES[P_ab[k].argmax(1)]) - base:+.3f})" for k in grp))

    open("out/taste_extra.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for f in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
            if any(f in x.name for x in font_manager.fontManager.ttflist):
                plt.rcParams["font.family"] = f; break
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(figsize=(7, 4))
        for ko, v in curves.items():
            ax.plot([20, 40, 60, 80, 100], v, marker="o", label=ko)
        ax.axhline(1 / 3, ls="--", c="gray", lw=1)
        ax.set_xlabel("학습에 쓴 데이터 비율 (%)"); ax.set_ylabel("macro-F1"); ax.legend()
        fig.tight_layout(); fig.savefig("out/fig_taste_learning.png", dpi=150)
    except Exception as e:
        log(f"그림 생략: {e}")
    log("완료 → out/taste_extra.txt")


if __name__ == "__main__":
    main()