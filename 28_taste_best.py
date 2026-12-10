"""
28단계: 지금까지 효과 있던 것 전부 합치기 (A안 작성자 입맛 + B안 리뷰 텍스트 + 모델 섞기)

입력
  · 숫자 특징 70개 = 레시피 55 + 리뷰 속 바꾼 방법 9 + 작성자 입맛 6   (14단계 npz)
  · 리뷰 텍스트 = 줄인 표현이 끝나는 곳까지의 앞부분 (정답을 읽는 뒤 문장은 안 씀)
    기본: 앞부분의 맛 단어(salty · sweet · dry · too · perfect …)도 지움 → 결과를 미리 말한 문장이 섞여도 새지 않게
    (--raw-text 로 맛 단어를 남긴 예전 방식)
쌓기 (stacking)
  · 텍스트 → TF-IDF + 로지스틱 회귀 → '부족 · 적당 · 과함' 확률 3개
  · 학습 데이터 안에서 다시 5조각으로 나눠 '자기 조각을 안 본' 텍스트 확률을 만들고 (정답 누설 방지)
    그 확률 3개를 숫자 특징 70개 옆에 붙임 → 73개
모델
  ① 랜덤 포레스트 70개 (A안)          ② 텍스트 로지스틱 (B안)
  ③ 랜덤 포레스트 73개 (A + B 쌓기)    ④ LightGBM 73개
  ⑤ 섞기 = ③ · ④ · ② 확률 평균  ← 최종 후보
  + 합친 모델(소금 · 설탕 · 지방 한 번에, '무엇을 줄였나'는 X 의 열)로도 ⑤ 를 같이
평가: 레시피 단위 70 / 10 / 20, test 5번 × 시드 3번 (나누는 방법을 3번 바꿔 평균 ± 표준편차)
      → 한 번 돌릴 때 생기는 ±0.02 흔들림을 줄여서 비교

입력  out/tc_data_*.npz (UX 가 있는 최신 14단계 결과), out/labeled_rule.csv
출력  out/taste_best.txt  ★ 요약
실행  python 28_taste_best.py          (5 ~ 15분)
      python 28_taste_best.py --quick  (시드 1번)
"""

import argparse
import importlib.util as _u
import itertools
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
_s = _u.spec_from_file_location("tc", "14_taste_change.py"); tc = _u.module_from_spec(_s); _s.loader.exec_module(tc)
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
T0 = time.time()
CLASSES = np.array([-1, 0, 1])
W_GRID = [0.5, 0.75, 1, 1.5, 2, 3, 4]
MODS = ["salt_down", "sugar_down", "fat_down"]
TASTE = {"salty": r"salt\w*|bland\w*|season\w*|flavou?r\w*|tasteless",
         "sweet": r"sweet\w*|sugary|bland\w*",
         "dryness": r"dry|dried|moist\w*|soggy|runny|watery|greasy|oily|crumbly|mushy|wet|tender|juicy"}
TASTE_COMMON = r"too|perfect\w*|great|delicious|good|loved?|yum\w*|tasty|wonderful|awful|bad"


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def mf1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def cw(y):
    w = {c: len(y) / (3 * max((y == c).sum(), 1)) for c in CLASSES}
    return np.array([w[v] for v in y])


def full3(P, cls):
    Q = np.zeros((len(P), 3)); Q[:, np.searchsorted(CLASSES, np.asarray(cls))] = P
    return Q


def group_folds(g, k, seed):
    u = np.unique(g); rng = np.random.default_rng(seed); rng.shuffle(u)
    f = {x: i % k for i, x in enumerate(u)}
    return np.array([f[x] for x in g])


# ── 모델 ──────────────────────────────────────────────────────────────
def text_fit_pred(T_tr, y_tr, T_te, C=1.0):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)
    A = vec.fit_transform(T_tr)
    m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(A, y_tr)
    return full3(m.predict_proba(vec.transform(T_te)), m.classes_)


def text_oof(T, y, g, seed, k=5):
    """학습 데이터 안에서 자기 조각을 안 본 텍스트 확률 (쌓기용)."""
    P = np.zeros((len(y), 3)); f = group_folds(g, k, seed + 100)
    for i in range(k):
        tr, te = f != i, f == i
        if te.any() and len(np.unique(y[tr])) > 1:
            P[te] = text_fit_pred(T[tr], y[tr], T[te])
    return P


def rf_fit_pred(X, y, Xte):
    m = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=10, max_features="sqrt",
                               n_jobs=-1, random_state=0).fit(X, y, sample_weight=cw(y))
    return full3(m.predict_proba(Xte), m.classes_)


def gb_fit_pred(X, y, Xte):
    k = np.searchsorted(CLASSES, y); present = np.unique(k)
    if lgb is not None:
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                               verbose=-1, random_state=0)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, random_state=0)
    m.fit(X, np.searchsorted(present, k), sample_weight=cw(y))
    P = np.zeros((len(Xte), 3)); P[:, present[np.asarray(m.classes_, int)]] = m.predict_proba(Xte)
    return P


def pick_w(P, y):
    best, bw = -1, np.ones(3)
    for wl, wh in itertools.product(W_GRID, W_GRID):
        s = mf1(y, CLASSES[(P * np.array([wl, 1, wh])).argmax(1)])
        if s > best + 1e-9:
            best, bw = s, np.array([wl, 1, wh])
    return bw


# ── 한 번의 평가 (시드 하나) ─────────────────────────────────────────
def evaluate(X, T, y, g, seed, strata=None):
    """반환: {모델: (test 예측, test 확률)}. 임계값은 바꾼 것(strata)마다 validation 에서 따로."""
    keys = ["rf70", "text", "rf73", "gb73", "mix"]
    pred = {k: np.zeros(len(y), int) for k in keys}; prob = {k: np.zeros((len(y), 3)) for k in keys}
    fo = group_folds(g, 5, seed)
    for i in range(5):
        dev, te = np.flatnonzero(fo != i), np.flatnonzero(fo == i)
        fi = group_folds(g[dev], 8, seed + 10 + i)
        tr, va = dev[fi != 0], dev[fi == 0]
        out = {}
        for part, (a, b) in {"va": (tr, va), "te": (dev, te)}.items():
            S_a = text_oof(T[a], y[a], g[a], seed)            # 학습 행: 자기 조각 안 본 텍스트 확률
            S_b = text_fit_pred(T[a], y[a], T[b])              # 평가 행: 학습 행 전체로 만든 텍스트 확률
            XA, XB = np.hstack([X[a], S_a]), np.hstack([X[b], S_b])
            o = {"rf70": rf_fit_pred(X[a], y[a], X[b]), "text": S_b,
                 "rf73": rf_fit_pred(XA, y[a], XB), "gb73": gb_fit_pred(XA, y[a], XB)}
            o["mix"] = (o["rf73"] + o["gb73"] + o["text"]) / 3
            out[part] = o
        for k in keys:
            Pv, Pt = out["va"][k], out["te"][k]
            if strata is None:
                pred[k][te] = CLASSES[(Pt * pick_w(Pv, y[va])).argmax(1)]
            else:
                for s in np.unique(strata):
                    mv, mt = strata[va] == s, strata[te] == s
                    w = pick_w(Pv[mv], y[va][mv]) if mv.sum() >= 20 else np.ones(3)
                    pred[k][te[mt]] = CLASSES[(Pt[mt] * w).argmax(1)]
            prob[k][te] = Pt
    return pred, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--raw-text", action="store_true", help="앞부분 글의 맛 단어를 지우지 않음")
    args = ap.parse_args()
    seeds = [0] if args.quick else [0, 1, 2]
    lab = pd.read_csv("out/labeled_rule.csv", usecols=["review"])
    out = []

    def say(s=""):
        print(s, flush=True); out.append(str(s))

    data = {}
    for mod in MODS:
        f = f"out/tc_data_{mod}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        if "UX" not in z.files:
            raise SystemExit(f"{f} 에 작성자 입맛(UX)이 없습니다. 최신 14_taste_change.py 를 먼저 다시 돌리세요.")
        rx = tc.MODS[mod][0]
        T = []
        for ri in z["rev_idx"]:
            t = str(lab.at[int(ri), "review"]).lower(); m = tc.first_real(t, rx)
            pre = t[:m.end()] if m else ""
            if not args.raw_text:
                pre = re.sub(rf"\b(?:{TASTE[tc.MODS[mod][1]]}|{TASTE_COMMON})\b", " ", pre)
            T.append(pre)
        names = [str(s) for s in z["names"]]
        data[mod] = dict(X=np.hstack([np.nan_to_num(z["X"].astype(float)), z["MX"].astype(float), z["UX"].astype(float)]),
                         T=np.array(T, dtype=object), y=z["y"].astype(int), g=z["groups"],
                         info=[str(s) for s in z["info"]],
                         common=[j for j, n in enumerate(names) if not n.startswith("재료:")], n55=len(names))

    say("═" * 92)
    say(f"전부 합치기: 숫자 70개 + 리뷰 텍스트(쌓기) + 모델 섞기 · 레시피 단위 70/10/20 · test 5번 × 시드 {len(seeds)}번")
    say("═" * 92)
    say(f"  리뷰 글: {'맛 단어 남김 (--raw-text)' if args.raw_text else '맛 단어 지움 (기본)'}")
    say(f"  GB = {'LightGBM' if lgb is not None else 'HistGradientBoosting (lightgbm 없음)'}")
    NAMES = {"rf70": "① 랜덤 포레스트 70개 (A안)", "text": "② 리뷰 텍스트 (B안)", "rf73": "③ 랜덤 포레스트 70 + 텍스트 확률 3",
             "gb73": "④ LightGBM 70 + 텍스트 확률 3", "mix": "⑤ ②③④ 섞기 (최종 후보)"}
    summary = []

    def show(ko, lo_w, hi_w, y, runs, tag=""):
        say(f"  {'모델':<34}{'macro-F1 평균 ± 표준편차':>24}{'정확도':>8}{lo_w[:5]:>8}{'적당':>6}{hi_w[:6]:>8}{'AUC과함':>9}")
        for k in NAMES:
            m = [mf1(y, r[0][k]) for r in runs]
            acc = np.mean([(r[0][k] == y).mean() for r in runs])
            cf = np.mean([f1_score(y, r[0][k], labels=CLASSES, average=None, zero_division=0) for r in runs], 0)
            auc = np.mean([roc_auc_score((y == 1).astype(int), r[1][k][:, 2]) for r in runs]) if 0 < (y == 1).mean() < 1 else np.nan
            say(f"  {NAMES[k]:<34}{np.mean(m):>14.3f} ± {np.std(m):.3f}{acc:>9.3f}{cf[0]:>8.2f}{cf[1]:>6.2f}{cf[2]:>8.2f}{auc:>9.3f}")
            summary.append({"구성": tag + NAMES[k], "바꾼 것": ko, "macro_F1": round(np.mean(m), 4), "표준편차": round(np.std(m), 4),
                            "정확도": round(acc, 4), "AUC_과함": round(auc, 4)})

    # (A) 바꾼 것마다 따로
    for mod, d in data.items():
        ko, lo_w, hi_w = d["info"]
        say(f"\n── {ko} · n = {len(d['y']):,} · X {len(d['y']):,} × {d['X'].shape[1]} + 텍스트 ──")
        runs = []
        for sd in seeds:
            log(f"{ko}: 시드 {sd}")
            runs.append(evaluate(d["X"], d["T"], d["y"], d["g"], sd))
        show(ko, lo_w, hi_w, d["y"], runs)

    # (B) 합친 모델 1개
    if len(data) >= 2:
        blocks, Ts, ys, gs, ss = [], [], [], [], []
        for k, (mod, d) in enumerate(data.items()):
            oh = np.zeros((len(d["y"]), len(data))); oh[:, k] = 1
            Xc = d["X"][:, d["common"] + list(range(d["n55"], d["X"].shape[1]))]     # 재료 유무 40개는 바꾼 것마다 달라서 뺌
            blocks.append(np.hstack([oh, Xc]))
            Ts += [f"__{mod}__ " + t for t in d["T"]]; ys.append(d["y"]); gs.append(d["g"]); ss.append(np.full(len(d["y"]), k))
        XP, TP, yP, gP, sP = np.vstack(blocks), np.array(Ts, dtype=object), np.concatenate(ys), np.concatenate(gs), np.concatenate(ss)
        say(f"\n── 합친 모델 1개 · n = {len(yP):,} · X {len(yP):,} × {XP.shape[1]} + 텍스트 "
            f"(무엇을 줄였나 3 + 원래 맛 · 영양 · 재료 벡터 15 + 바꾼 방법 9 + 작성자 입맛 6) ──")
        runs = []
        for sd in seeds:
            log(f"합친 모델: 시드 {sd}")
            runs.append(evaluate(XP, TP, yP, gP, sd, strata=sP))
        for k, (mod, d) in enumerate(data.items()):
            m = sP == k
            say(f"  [{d['info'][0]}]")
            show(d["info"][0], d["info"][1], d["info"][2], yP[m],
                 [({kk: v[m] for kk, v in r[0].items()}, {kk: v[m] for kk, v in r[1].items()}) for r in runs], tag="(합친) ")

    pd.DataFrame(summary).to_csv("out/taste_best.csv", index=False, encoding="utf-8-sig")
    say(f"\n소요 {time.time() - T0:.0f}초 → out/taste_best.txt · taste_best.csv")
    open("out/taste_best.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()