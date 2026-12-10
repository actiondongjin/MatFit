"""
25단계: 맛 변화 예측 — 최종 모델 (12/4 피드백 반영)

문제 정의 (교수님 질문에 대한 답)
  · 분류(classification)다. 회귀 아님. y 는 세 갈래 중 하나: 부족(0) / 적당(1) / 과함(2)
      소금 줄임: 싱겁다 / 딱 적당 / 여전히 짜다
      설탕 줄임: 덜 달다 / 딱 적당 / 여전히 달다
      지방 줄임: 질척하다 / 딱 적당 / 퍽퍽하다
  · 한 행 = "줄였다"고 쓴 리뷰 1건. X 는 n × p 행렬, y 는 n × 1 (열 1개)
  · 두 가지 구성을 비교
      (A) 바꾼 것마다 모델 3개  : X(n × 64) → y        (n = 지방 2,040 · 소금 699 · 설탕 2,046 정도)
      (B) 하나로 합친 모델 1개  : X(n × p) → y, '무엇을 줄였나(소금 · 설탕 · 지방)'를 X 의 열로 넣음
  · X = 레시피 특징 55개 (14단계) + 리뷰 속 '어떻게 바꿨나' 9개 (14단계 mod_detail)
      정답을 만드는 '바꾼 표현 뒤 문장의 맛 단어'는 X 에 절대 넣지 않음

평가: 레시피 단위 train 70 / validation 10 / test 20
  · test 20% = 레시피를 5조각으로 나눠 한 조각씩 (5번 → 모든 리뷰가 한 번씩 test)
  · 나머지 80% 중 1/8(전체의 10%)을 validation → 트리 잎 크기 · 클래스별 임계값을 고름
  · 고른 값으로 train+validation 다시 학습 → test 채점
  · 모델은 랜덤 포레스트 (22단계 1위)
  · 이웃 레시피 결과: 재료 벡터가 비슷한 레시피 20개에서 줄였을 때 부족 · 과함 비율 (학습 폴드 안에서만 계산)
  · 이진 모델도 따로 학습: '여전히 과함 vs 아님', '맛 변함 vs 딱 적당' (3갈래보다 얼마나 쉬워지나)
  · 보고: 정확도(accuracy) · macro-F1 [95% 신뢰구간] · 클래스별 F1 · 이진(여전히 과함 vs 아님) F1 · AUC
          비교 기준: 모두 '적당'으로 찍기

입력  out/tc_data_*.npz (14단계를 다시 돌린 것: MX 가 들어 있어야 함), data/RAW_recipes.csv, out/labeled_rule.csv
출력  out/taste_final.txt          ★ 요약 (이 파일을 보내주면 됨)
      out/taste_final_eval.csv     구성별 · 바꾼 것별 성능
      out/taste_matrix.txt         X · y 행렬 설명 (발표용 표 그대로)
      out/taste_variables.csv      변수 사전 (변수 이름 · 뜻 · 값 · 출처)
      out/taste_matrix_example.csv 실제 행 예시 (바꾼 것마다 4건, 리뷰 원문 포함)
실행  python 25_taste_final.py          (5 ~ 15분)
      python 25_taste_final.py --quick  (확인용)
"""

import argparse
import ast
import glob
import itertools
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
CLASSES = np.array([-1, 0, 1])
UG = None
LEAF_GRID = [5, 10, 20, 40]
W_GRID = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
MOD_ORDER = ["salt_down", "sugar_down", "fat_down"]


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def mf1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def cf1(y, p):
    return f1_score(y, p, labels=CLASSES, average=None, zero_division=0)


def cw(y):
    w = {c: len(y) / (3 * max((y == c).sum(), 1)) for c in CLASSES}
    return np.array([w[v] for v in y])


def rf_proba(Xtr, ytr, Xte, leaf, n_est):
    k = np.searchsorted(CLASSES, ytr); present = np.unique(k)
    m = RandomForestClassifier(n_estimators=n_est, max_depth=12, min_samples_leaf=leaf, max_features="sqrt",
                               n_jobs=-1, random_state=0)
    m.fit(Xtr, np.searchsorted(present, k), sample_weight=cw(ytr))
    P = np.zeros((len(Xte), 3)); P[:, present[np.asarray(m.classes_, int)]] = m.predict_proba(Xte)
    return P


def pick_w(P, y):
    best, bw = -1, (1.0, 1.0)
    for wl, wh in itertools.product(W_GRID, W_GRID):
        s = mf1(y, CLASSES[(P * np.array([wl, 1, wh])).argmax(1)])
        if s > best + 1e-9:
            best, bw = s, (wl, wh)
    return bw


def run_cv(X, y, g, n_est, folds=5, strata=None, extra=None):
    """extra(ref, qry): 학습에 쓰는 행(ref)만 보고 만든 추가 특징 (이웃 레시피 결과). 정답 누설 방지."""
    ad = (lambda r, q: np.hstack([X[q], extra(r, q)])) if extra else (lambda r, q: X[q])
    """레시피 단위 70 / 10 / 20. 반환: test 예측(임계값 적용), test 확률, 회차별 고른 값."""
    pred = np.zeros(len(y), int); P_all = np.zeros((len(y), 3)); picks = []
    for fo, (dev, te) in enumerate(GroupKFold(n_splits=folds).split(X, y, g)):
        tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=1 / 8, random_state=fo).split(X[dev], y[dev], g[dev]))
        tr, va = dev[tr_i], dev[va_i]
        best, leaf_b, Pv_b = -1, LEAF_GRID[0], None
        for leaf in LEAF_GRID:
            Pv = rf_proba(ad(tr, tr), y[tr], ad(tr, va), leaf, n_est)
            s = mf1(y[va], CLASSES[Pv.argmax(1)])
            if s > best:
                best, leaf_b, Pv_b = s, leaf, Pv
        if strata is None:
            w = {None: pick_w(Pv_b, y[va])}
        else:   # 합친 모델: 바꾼 것마다 임계값을 따로
            w = {s: pick_w(Pv_b[strata[va] == s], y[va][strata[va] == s]) if (strata[va] == s).sum() >= 20 else (1, 1)
                 for s in np.unique(strata)}
        Pt = rf_proba(ad(dev, dev), y[dev], ad(dev, te), leaf_b, n_est)
        P_all[te] = Pt
        for s, (wl, wh) in w.items():
            m = np.ones(len(te), bool) if s is None else strata[te] == s
            pred[te[m]] = CLASSES[(Pt[m] * np.array([wl, 1, wh])).argmax(1)]
        picks.append((leaf_b, w))
    return pred, P_all, picks


NB_K, NB_M = 20, 5     # 이웃 레시피 수 · 이웃이 적을 때 전체 비율 쪽으로 당기는 강도


def make_neighbor(y, g, V):
    """이웃 레시피 결과 특징 3개: 재료 벡터가 비슷한 레시피(코사인 상위 20개)에서
    줄였을 때 '부족' 비율 · '과함' 비율 · 이웃과의 평균 유사도.
    ref(학습 행)만 보고 계산하고, 자기 레시피는 이웃에서 뺀다 → test 정답이 섞이지 않음."""
    def f(ref, qry):
        rg, inv = np.unique(g[ref], return_inverse=True)
        n = np.bincount(inv).astype(float)
        lo = np.bincount(inv, weights=(y[ref] == -1).astype(float))
        hi = np.bincount(inv, weights=(y[ref] == 1).astype(float))
        p_lo, p_hi = lo.sum() / n.sum(), hi.sum() / n.sum()
        VR = V[np.searchsorted(UG, rg)]
        qg = g[qry]; uq, qi = np.unique(qg, return_inverse=True)
        S = V[np.searchsorted(UG, uq)] @ VR.T
        S[uq[:, None] == rg[None, :]] = -np.inf               # 자기 레시피 제외
        k = min(NB_K, S.shape[1])
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        st = np.take_along_axis(S, top, 1); w = np.clip(st, 0, None); w[~np.isfinite(w)] = 0
        f_lo = ((w * lo[top]).sum(1) + NB_M * p_lo) / ((w * n[top]).sum(1) + NB_M)
        f_hi = ((w * hi[top]).sum(1) + NB_M * p_hi) / ((w * n[top]).sum(1) + NB_M)
        sim = np.where(np.isfinite(st), st, 0).mean(1)
        return np.c_[f_lo, f_hi, sim][qi]
    return f


def load_vecs(groups):
    """레시피 재료 벡터 (13단계 out/recipe_vecs.npz) → 단위 길이로. 없는 레시피는 0."""
    global UG
    UG = np.unique(groups)
    if not os.path.exists("out/recipe_vecs.npz"):
        return None
    z = np.load("out/recipe_vecs.npz")
    idx = pd.Series(np.arange(len(z["ids"])), index=z["ids"])
    pos = idx.reindex(UG).to_numpy()
    V = np.zeros((len(UG), z["ingr"].shape[1]))
    ok = ~np.isnan(pos)
    V[ok] = z["ingr"][pos[ok].astype(int)]
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    return V


def run_cv_bin(X, yb, g, n_est, folds=5):
    """이진(1 = 양성) 모델. 같은 레시피 단위 70 / 10 / 20. validation 에서 잎 크기 · 판정 기준(확률 컷)을 고름."""
    prob = np.zeros(len(yb)); pred = np.zeros(len(yb), int); cuts = []
    for fo, (dev, te) in enumerate(GroupKFold(n_splits=folds).split(X, yb, g)):
        tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=1 / 8, random_state=fo).split(X[dev], yb[dev], g[dev]))
        tr, va = dev[tr_i], dev[va_i]

        def fit(a, b, leaf):
            w = np.where(yb[a] == 1, len(a) / (2 * max(yb[a].sum(), 1)), len(a) / (2 * max((1 - yb[a]).sum(), 1)))
            m = RandomForestClassifier(n_estimators=n_est, max_depth=12, min_samples_leaf=leaf, max_features="sqrt",
                                       n_jobs=-1, random_state=0)
            m.fit(X[a], yb[a], sample_weight=w)
            return m.predict_proba(X[b])[:, list(m.classes_).index(1)] if 1 in m.classes_ else np.zeros(len(b))

        best = (-1, LEAF_GRID[0], 0.5)
        for leaf in LEAF_GRID:
            pv = fit(tr, va, leaf)
            for c in np.arange(0.2, 0.81, 0.05):
                s = f1_score(yb[va], (pv >= c).astype(int), average="macro", zero_division=0)
                if s > best[0] + 1e-9:
                    best = (s, leaf, c)
        prob[te] = fit(dev, te, best[1]); pred[te] = (prob[te] >= best[2]).astype(int); cuts.append(best[2])
    return pred, prob, cuts


def bin_report(yb, pred, prob):
    rng = np.random.default_rng(0); bs = []
    for _ in range(500):
        i = rng.integers(0, len(yb), len(yb)); bs.append(f1_score(yb[i], pred[i], average="macro", zero_division=0))
    return {"정확도": (pred == yb).mean(), "macro_F1": f1_score(yb, pred, average="macro", zero_division=0),
            "CI_lo": np.percentile(bs, 2.5), "CI_hi": np.percentile(bs, 97.5),
            "양성_F1": f1_score(yb, pred, zero_division=0),
            "양성_재현율": (pred[yb == 1] == 1).mean() if yb.sum() else np.nan,
            "양성_정밀도": (yb[pred == 1] == 1).mean() if pred.sum() else np.nan,
            "AUC": roc_auc_score(yb, prob) if 0 < yb.mean() < 1 else np.nan}


def boot_ci(y, p, n=500, seed=0):
    rng = np.random.default_rng(seed); s = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); s.append(mf1(y[i], p[i]))
    return np.percentile(s, [2.5, 97.5])


def report(y, pred, P):
    f = cf1(y, pred); lo, hi = boot_ci(y, pred)
    hi_true = (y == 1).astype(int)
    r = {"정확도": (pred == y).mean(), "macro_F1": mf1(y, pred), "CI_lo": lo, "CI_hi": hi,
         "F1_부족": f[0], "F1_적당": f[1], "F1_과함": f[2],
         "이진_과함_F1": f1_score(hi_true, (pred == 1).astype(int), zero_division=0),
         "AUC_과함": roc_auc_score(hi_true, P[:, 2]) if 0 < hi_true.mean() < 1 else np.nan,
         "AUC_적당아님": roc_auc_score((y != 0).astype(int), 1 - P[:, 1]) if 0 < (y != 0).mean() < 1 else np.nan}
    return r


def maj_report(y):
    p = np.zeros(len(y), int)
    return {"정확도": (p == y).mean(), "macro_F1": mf1(y, p)}


def parse_list(s):
    try:
        v = ast.literal_eval(s); return [str(x).strip().lower() for x in v]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_est = 100 if args.quick else 300
    out, rows = [], []

    def say(s=""):
        print(s, flush=True); out.append(str(s))

    data = {}
    for mod in MOD_ORDER:
        f = f"out/tc_data_{mod}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        if "MX" not in z.files:
            raise SystemExit(f"{f} 에 MX(리뷰 속 바꾼 방법)가 없습니다. 새 14_taste_change.py 를 먼저 다시 돌리세요.")
        data[mod] = {k: z[k] for k in z.files}
    if not data:
        raise SystemExit("out/tc_data_*.npz 가 없습니다. python 14_taste_change.py 를 먼저 돌리세요.")

    say("═" * 88)
    say("맛 변화 예측 — 최종 모델 (랜덤 포레스트 · 레시피 단위 train 70 / validation 10 / test 20, test 5번)")
    say("═" * 88)
    say("과제: 분류 (y = 부족 / 적당 / 과함 중 하나, 회귀 아님) · 한 행 = '줄였다'고 쓴 리뷰 1건")
    say("임계값: validation 에서 부족 · 과함 쪽에 곱할 가중을 골라 test 에 적용")

    # ── (A) 바꾼 것마다 모델 3개 ──
    pooled_parts = []
    for mod, z in data.items():
        X = np.nan_to_num(z["X"].astype(float)); MX = z["MX"].astype(float)
        y = z["y"].astype(int); g = z["groups"]
        ko, lo_w, hi_w = [str(s) for s in z["info"]]
        say(f"\n── {ko} · n = {len(y):,} ──────────────────────────────────────────")
        dist = [(y == c).mean() * 100 for c in CLASSES]
        say(f"  y 분포  {lo_w} {dist[0]:.1f}% · 딱 적당 {dist[1]:.1f}% · {hi_w} {dist[2]:.1f}%")
        mj = maj_report(y)
        say(f"  {'구성':<34}{'정확도':>7}{'macro-F1 [95% CI]':>24}{lo_w[:5]:>8}{'적당':>6}{hi_w[:6]:>8}{'과함 이진F1':>11}{'AUC과함':>8}")
        say(f"  {'모두 적당으로 찍기 (기준)':<34}{mj['정확도']:>7.3f}{mj['macro_F1']:>13.3f}{'':>11}")
        rows.append({"구성": "기준(모두 적당)", "바꾼 것": ko, "n": len(y), **mj})
        V = load_vecs(g)
        configs = [(f"레시피 특징 {X.shape[1]}개 (기존)", X, None),
                   (f"+ 리뷰 속 바꾼 방법 {MX.shape[1]}개 = {X.shape[1] + MX.shape[1]}개", np.hstack([X, MX]), None)]
        if V is not None:
            configs.append((f"++ 이웃 레시피 결과 3개 = {X.shape[1] + MX.shape[1] + 3}개", np.hstack([X, MX]), make_neighbor(y, g, V)))
        for cname, XX, ext in configs:
            log(f"{ko}: {cname}")
            pred, P, picks = run_cv(XX, y, g, n_est, extra=ext)
            r = report(y, pred, P)
            say(f"  {cname:<34}{r['정확도']:>7.3f}{r['macro_F1']:>11.3f} [{r['CI_lo']:.2f}–{r['CI_hi']:.2f}]"
                f"{r['F1_부족']:>8.2f}{r['F1_적당']:>6.2f}{r['F1_과함']:>8.2f}{r['이진_과함_F1']:>11.2f}{r['AUC_과함']:>8.3f}")
            rows.append({"구성": cname, "바꾼 것": ko, "n": len(y), **r})
            if cname.startswith("+ "):
                leaf = pd.Series([p[0] for p in picks]).mode()[0]
                wl = np.median([p[1][None][0] for p in picks]); wh = np.median([p[1][None][1] for p in picks])
                say(f"    고른 값 (회차 중앙값): 잎 최소 {leaf} · 임계값 가중 {lo_w} ×{wl:g} / {hi_w} ×{wh:g}")
                # 바꾼 방법별 결과 비율 (어떤 방법이 '여전히 과함'과 관련 있나)
                mxn = [str(s) for s in z["mx_names"]]
                parts = []
                for j, n in enumerate(mxn):
                    on = MX[:, j] > 0
                    if on.sum() >= 15:
                        parts.append(f"{n.split(':')[1]}({on.sum()}건) {hi_w} {(y[on] == 1).mean() * 100:.0f}% · {lo_w} {(y[on] == -1).mean() * 100:.0f}%")
                say(f"    바꾼 방법별 결과  (전체 {hi_w} {dist[2]:.0f}% · {lo_w} {dist[0]:.0f}%)")
                for p_ in parts:
                    say(f"      {p_}")
        if V is not None:
            nbf = make_neighbor(y, g, V)(np.arange(len(y)), np.arange(len(y)))
            say(f"    이웃 레시피: 비슷한 레시피 {NB_K}개 (재료 벡터 코사인 유사도) · 이웃과 평균 유사도 "
                f"중앙값 {np.median(nbf[:, 2]):.2f} (하위 10% {np.percentile(nbf[:, 2], 10):.2f} · 상위 10% {np.percentile(nbf[:, 2], 90):.2f})")
        pooled_parts.append((mod, z))

        # ── 이진 모델 (같은 64개 특징 · 같은 분할): 3갈래보다 얼마나 쉬워지나 ──
        XX = np.hstack([X, MX])
        tasks = [(f"여전히 과함 vs 아님", (y == 1).astype(int), f"{hi_w}", f"{lo_w} + 딱 적당"),
                 (f"맛 변함 vs 딱 적당", (y != 0).astype(int), f"{lo_w} + {hi_w}", "딱 적당")]
        say(f"  이진 모델 (64개 특징 · 같은 70/10/20 분할 · 판정 기준은 validation 에서 고름)")
        say(f"    {'과제':<22}{'양성 비율':>8}{'정확도':>8}{'기준 정확도':>10}{'macro-F1 [95% CI]':>24}{'양성 F1':>8}{'재현율':>7}{'정밀도':>7}{'AUC':>7}")
        for tname, yb, pos, neg in tasks:
            if yb.sum() < 20:
                continue
            log(f"{ko}: 이진 {tname}")
            pb_, pr_, cuts = run_cv_bin(XX, yb, g, n_est)
            r = bin_report(yb, pb_, pr_)
            say(f"    {tname:<22}{yb.mean() * 100:>7.1f}%{r['정확도']:>8.3f}{max(yb.mean(), 1 - yb.mean()):>10.3f}"
                f"{r['macro_F1']:>11.3f} [{r['CI_lo']:.2f}–{r['CI_hi']:.2f}]{r['양성_F1']:>8.2f}{r['양성_재현율']:>7.2f}"
                f"{r['양성_정밀도']:>7.2f}{r['AUC']:>7.3f}")
            say(f"      (양성 = {pos} · 음성 = {neg} · 판정 확률 컷 중앙값 {np.median(cuts):.2f})")
            rows.append({"구성": f"이진: {tname}", "바꾼 것": ko, "n": len(yb), **r})

    # ── (B) 하나로 합친 모델: '무엇을 줄였나'를 X 의 열로 ──
    if len(pooled_parts) >= 2:
        log("합친 모델: 재료 목록 읽기")
        rec = pd.read_csv("data/RAW_recipes.csv", usecols=["id", "ingredients"]).set_index("id")
        try:
            from ing_canon import canon
        except Exception:
            canon = lambda s: s
        ing_union = []
        for mod, z in pooled_parts:
            for n in z["names"]:
                n = str(n)
                if n.startswith("재료:") and n[3:] not in ing_union:
                    ing_union.append(n[3:])
        all_g = np.unique(np.concatenate([z["groups"] for _, z in pooled_parts]))
        ing_sets = {r: set(canon(x) for x in parse_list(rec.at[r, "ingredients"])) if r in rec.index else set() for r in all_g}
        blocks, ys, gs, strata = [], [], [], []
        for k, (mod, z) in enumerate(pooled_parts):
            names = [str(s) for s in z["names"]]
            X = np.nan_to_num(z["X"].astype(float))
            common = [j for j, n in enumerate(names) if not n.startswith("재료:")]   # 원래 맛 4 · 영양 3 · 재료 벡터 8
            ING = np.array([[t in ing_sets[r] for t in ing_union] for r in z["groups"]], float)
            onehot = np.zeros((len(X), len(pooled_parts))); onehot[:, k] = 1
            blocks.append(np.hstack([onehot, X[:, common], ING, z["MX"].astype(float)]))
            ys.append(z["y"].astype(int)); gs.append(z["groups"]); strata.append(np.full(len(X), k))
        common_names = [str(n) for n in pooled_parts[0][1]["names"] if not str(n).startswith("재료:")]
        XP, yP, gP, sP = np.vstack(blocks), np.concatenate(ys), np.concatenate(gs), np.concatenate(strata)
        pP = XP.shape[1]
        say(f"\n── (B) 하나로 합친 모델 · n = {len(yP):,} · X {len(yP):,} × {pP} ──────────────────────")
        say(f"  X = 무엇을 줄였나 {len(pooled_parts)} (소금/설탕/지방 원-핫) + 원래 맛 · 영양 · 재료 벡터 {len(common_names)} "
            f"+ 재료 유무 {len(ing_union)} (세 목록 합집합) + 리뷰 속 바꾼 방법 {pooled_parts[0][1]['MX'].shape[1]}")
        say("  y = 0 부족 / 1 적당 / 2 과함 (무엇을 줄였나에 따라 뜻이 정해짐: 설탕이면 0 덜 달다 · 2 여전히 달다)")
        log("합친 모델 교차검증")
        pred, P, _ = run_cv(XP, yP, gP, n_est, strata=sP)
        say(f"  {'바꾼 것':<10}{'정확도':>7}{'macro-F1':>10}{'(A) 따로 모델':>14}")
        for k, (mod, z) in enumerate(pooled_parts):
            m = sP == k; ko = str(z["info"][0])
            r = report(yP[m], pred[m], P[m])
            a = [x for x in rows if x["바꾼 것"] == ko and str(x["구성"]).startswith("+")]
            say(f"  {ko:<10}{r['정확도']:>7.3f}{r['macro_F1']:>10.3f}{a[0]['macro_F1'] if a else float('nan'):>14.3f}")
            rows.append({"구성": f"(B) 합친 모델 1개 ({pP}개 특징)", "바꾼 것": ko, "n": int(m.sum()), **r})
        r = report(yP, pred, P)
        say(f"  {'전체':<10}{r['정확도']:>7.3f}{r['macro_F1']:>10.3f}")

    pd.DataFrame(rows).round(4).to_csv("out/taste_final_eval.csv", index=False, encoding="utf-8-sig")

    # ── 행렬 설명 · 변수 사전 · 예시 행 ──
    write_matrix_docs(data)
    say(f"\n소요 {time.time() - T0:.0f}초 → out/taste_final.txt · taste_matrix.txt · taste_variables.csv · taste_matrix_example.csv")
    open("out/taste_final.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


def describe(n, ko, lo_w, hi_w):
    if n == "원래 맛 강도":
        return ("원래 맛", "같은 레시피의 다른 리뷰들이 이 맛 축에 준 평균 점수 (자기 리뷰 제외, 리뷰가 적으면 전체 평균 쪽으로 당김)", "-2 ~ +2")
    if n.startswith("원래") and n.endswith("비율"):
        return ("원래 맛", f"같은 레시피의 다른 리뷰 중 '{n[3:-3]}'라고 한 비율", "0 ~ 1")
    if n == "리뷰 수(log)":
        return ("원래 맛", "그 레시피의 이 맛 축 리뷰 수 (log)", "0 ~")
    if n.endswith("%DV"):
        return ("영양", "줄인 영양소의 1인분 하루 권장량 대비 % (Food.com 제공)", "0 ~ 500")
    if n == "칼로리":
        return ("영양", "1인분 칼로리", "0 ~ 3000")
    if n == "재료 수":
        return ("영양", "재료 개수", "1 ~")
    if n.startswith("재료:"):
        return ("재료 유무", f"재료 '{n[3:]}' 가 들어 있나", "0 / 1")
    if n.startswith("재료벡터"):
        return ("재료 벡터", "재료 Word2Vec 평균 벡터를 SVD 로 8차원 요약한 값 (요리 종류)", "실수")
    if n.startswith("바꾼 방법:"):
        return ("리뷰 속 바꾼 방법", f"리뷰에 '{n.split(':')[1]}' 표현이 있나 (맛 결과 단어는 안 씀)", "0 / 1")
    return ("", "", "")


def write_matrix_docs(data):
    lines, var_rows, ex_rows = [], [], []
    lab = None
    if os.path.exists("out/labeled_rule.csv"):
        lab = pd.read_csv("out/labeled_rule.csv", usecols=["recipe_id", "review", "name"])
    lines.append("X · y 행렬 정리 (발표용)")
    lines.append("=" * 70)
    lines.append("한 행 = '줄였다'고 쓴 리뷰 1건 · 과제 = 분류 (회귀 아님) · 바꾼 것마다 모델 1개, y 는 열 1개")
    for mod, z in data.items():
        ko, lo_w, hi_w = [str(s) for s in z["info"]]
        names = [str(s) for s in z["names"]] + [str(s) for s in z["mx_names"]]
        X = np.hstack([np.nan_to_num(z["X"].astype(float)), z["MX"].astype(float)]); y = z["y"].astype(int)
        grp = pd.Series([describe(n, ko, lo_w, hi_w)[0] for n in names]).value_counts()
        lines.append(f"\n[{ko}]  X: {X.shape[0]:,} × {X.shape[1]}   y: {X.shape[0]:,} × 1")
        lines.append("   X 열 묶음: " + " · ".join(f"{k} {v}" for k, v in grp.items()))
        lines.append(f"   y 값: 0 = {lo_w} ({(y == -1).sum():,}건) · 1 = 딱 적당 ({(y == 0).sum():,}건) · 2 = {hi_w} ({(y == 1).sum():,}건)")
        for n in names:
            grp_, desc, rng = describe(n, ko, lo_w, hi_w)
            var_rows.append({"바꾼 것": ko, "변수": n, "묶음": grp_, "뜻": desc, "값 범위": rng})
        var_rows.append({"바꾼 것": ko, "변수": "y", "묶음": "정답",
                         "뜻": f"바꾼 표현 '뒤' 문장의 맛 단어를 규칙(JAR 사전 + 부정어)으로 읽음",
                         "값 범위": f"0 {lo_w} / 1 딱 적당 / 2 {hi_w}"})
        # 예시 행: 클래스마다 골고루 4건
        rng_ = np.random.default_rng(0); pick = []
        for c in [1, 0, -1, 1]:
            idx = np.flatnonzero(y == c)
            idx = [i for i in idx if i not in pick]
            if idx:
                pick.append(int(rng_.choice(idx)))
        show = [j for j, n in enumerate(names) if not n.startswith("재료:") and not n.startswith("재료벡터")][:9]
        ing_cols = [j for j, n in enumerate(names) if n.startswith("재료:")][:4]
        for i in pick:
            row = {"바꾼 것": ko, "recipe_id": z["groups"][i]}
            if lab is not None and "rev_idx" in z:
                ri = int(z["rev_idx"][i])
                if ri in lab.index:
                    row["레시피"] = lab.at[ri, "name"]; row["리뷰(앞 200자)"] = str(lab.at[ri, "review"])[:200]
            for j in show + ing_cols:
                row[names[j]] = round(float(X[i, j]), 3)
            mx_on = [n.split(":")[1] for j, n in enumerate(names) if n.startswith("바꾼 방법:") and X[i, j] > 0]
            row["바꾼 방법(켜진 것)"] = ", ".join(mx_on) or "-"
            row["y"] = {-1: f"0 {lo_w}", 0: "1 딱 적당", 1: f"2 {hi_w}"}[int(y[i])]
            ex_rows.append(row)
    open("out/taste_matrix.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    pd.DataFrame(var_rows).to_csv("out/taste_variables.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ex_rows).to_csv("out/taste_matrix_example.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()