"""
22단계: 맛 변화 예측 — 분류 모델 비교 (교수님 피드백 반영판)

피드백
  · 다수 클래스 · 고정값 로지스틱은 빼고, 실제로 비교할 모델만 둔다.
  · 부스팅 계열(XGBoost 등)도 여러 개 써 본다.
  · 평가는 train 70 / validation 20 / test 10:
      validation 으로 하이퍼파라미터를 고르고 → 그 값으로 train+validation 에 다시 학습 → test 채점.

모델 (모두 같은 특징 55개 · 같은 클래스 가중치)
  ① 다항 로지스틱            C
  ② 순서형 로지스틱          l2 (21단계에서 끝값 1000이 자주 뽑혀 범위를 10000까지 넓힘)
  ③ 랜덤 포레스트            트리 깊이 · 잎 최소 표본 (배깅 계열 비교용)
  ④ 그래디언트 부스팅 (sklearn HistGB)  학습률 · 깊이 · 반복
  ⑤ XGBoost                 학습률 · 깊이 · 트리 수
  ⑥ LightGBM                학습률 · 잎 수 · 트리 수
  (xgboost / lightgbm 이 설치돼 있지 않으면 그 모델만 건너뜀)

평가 (레시피 단위로 나눔 — 같은 레시피의 리뷰가 학습과 test에 같이 들어가지 않게)
  test 10% 를 바꿔 가며 10번 반복 → 모든 리뷰가 test 로 한 번씩 채점됨
    각 회차: 나머지 90% 를 train 70 / validation 20 으로 나눔
             → validation macro-F1 이 가장 높은 하이퍼파라미터 선택
             → 그 값으로 train+validation(90%) 에 다시 학습 → test 10% 예측
  지표: macro-F1 (부족 · 적당 · 과함 F1 평균) + 클래스별 F1
        AUC(‘적당 아님’) : “줄여도 괜찮을까?”를 예/아니오로 볼 때 얼마나 잘 가르나
        ECE            : 화면에 보여주는 확률(사전 비율 보정 후)이 실제 비율과 얼마나 맞나 (작을수록 좋음)

입력  out/tc_data_*.npz   (python 14_taste_change.py 를 한 번 돌리면 생김)
출력  out/taste_models.txt        ★ 요약 (이 파일을 보내주면 됨)
      out/taste_models_summary.csv 모델별 전체 성능 (23단계 SHAP 이 1위 모델을 고를 때 씀)
      out/taste_models_eval.csv   모델별 · 회차별 성능
      out/taste_models_hp.csv     회차별로 고른 하이퍼파라미터
      out/fig_taste_models.png    모델별 macro-F1 비교

실행  python 22_taste_models.py           (몇 분)
      python 22_taste_models.py --quick   (빠르게 확인용)
"""

import argparse
import glob
import itertools
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
CLASSES = np.array([-1, 0, 1])

# 21단계의 순서형 로지스틱 · 클래스 가중치를 그대로 씀
import importlib.util as _u
_s = _u.spec_from_file_location("tt", "21_taste_tune.py"); _tt = _u.module_from_spec(_s); _s.loader.exec_module(_tt)
Ordinal, class_weights = _tt.Ordinal, _tt.class_weights

try:
    import xgboost as xgb
except Exception:
    xgb = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def macro_f1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def grids(quick):
    q = quick
    g = {
        "다항 로지스틱": [dict(C=c) for c in ([0.01, 1] if q else [0.001, 0.01, 0.1, 1, 10])],
        "순서형 로지스틱": [dict(l2=v) for v in ([10, 1000] if q else [1, 10, 100, 1000, 3000, 10000])],
        "랜덤 포레스트": [dict(depth=d, leaf=l) for d, l in itertools.product([8] if q else [6, 12, None], [10] if q else [5, 20])],
        "그래디언트 부스팅": [dict(lr=a, depth=b, iter=c) for a, b, c in
                       itertools.product([0.1] if q else [0.05, 0.1], [2, 3], [100] if q else [100, 300])],
    }
    if xgb is not None:
        g["XGBoost"] = [dict(lr=a, depth=b, n=c) for a, b, c in
                        itertools.product([0.1] if q else [0.05, 0.1], [2, 3] if q else [2, 3, 4], [100] if q else [100, 300])]
    if lgb is not None:
        g["LightGBM"] = [dict(lr=a, leaves=b, n=c) for a, b, c in
                         itertools.product([0.1] if q else [0.05, 0.1], [4, 8] if q else [4, 8, 15], [100] if q else [100, 300])]
    return g


SCALE = {"다항 로지스틱", "순서형 로지스틱"}   # 표준화가 필요한 모델 (트리는 상관없음)


def make(name, hp):
    if name == "다항 로지스틱":
        return LogisticRegression(C=hp["C"], max_iter=3000)
    if name == "순서형 로지스틱":
        return Ordinal(l2=hp["l2"])
    if name == "랜덤 포레스트":
        return RandomForestClassifier(n_estimators=300, max_depth=hp["depth"], min_samples_leaf=hp["leaf"],
                                      max_features="sqrt", n_jobs=-1, random_state=0)
    if name == "그래디언트 부스팅":
        return HistGradientBoostingClassifier(learning_rate=hp["lr"], max_depth=hp["depth"], max_iter=hp["iter"],
                                              l2_regularization=1.0, random_state=0)
    if name == "XGBoost":
        return xgb.XGBClassifier(learning_rate=hp["lr"], max_depth=hp["depth"], n_estimators=hp["n"],
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                 tree_method="hist", n_jobs=4, random_state=0, verbosity=0)
    if name == "LightGBM":
        return lgb.LGBMClassifier(learning_rate=hp["lr"], num_leaves=hp["leaves"], n_estimators=hp["n"],
                                  min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  reg_lambda=1.0, n_jobs=4, random_state=0, verbose=-1)


def fit_proba(name, hp, Xtr, ytr, Xte):
    """클래스 가중치로 학습 → test 확률 (열 순서 = 부족 · 적당 · 과함)"""
    if name in SCALE:
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    k = np.searchsorted(CLASSES, ytr)                     # 0 · 1 · 2 (XGBoost 는 0부터 시작하는 라벨 필요)
    m = make(name, hp)
    sw = class_weights(ytr)
    if isinstance(m, Ordinal):
        m.fit(Xtr, ytr, sw=sw)
        return m.predict_proba(Xte)
    present = np.unique(k)                                # 학습 조각에 없는 클래스가 있어도 되게
    m.fit(Xtr, np.searchsorted(present, k), sample_weight=sw)
    P = np.zeros((len(Xte), 3))
    P[:, present[np.asarray(m.classes_, int)]] = m.predict_proba(Xte)
    return P


def ece(conf, correct, bins=10):
    e, n = 0.0, len(conf)
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=10, help="test 10%% 를 몇 번 바꿔 가며 채점할지")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob("out/tc_data_*.npz"))
    if not files:
        raise SystemExit("out/tc_data_*.npz 가 없습니다. python 14_taste_change.py 를 먼저 한 번 돌리세요.")
    G = grids(args.quick)
    skipped = [n for n, lib in (("XGBoost", xgb), ("LightGBM", lgb)) if lib is None]

    out, rows, hp_rows, summary, sum_rows = [], [], [], [], []

    def say(s=""):
        print(s, flush=True)
        out.append(str(s))

    say("═" * 84)
    say("맛 변화 예측 — 분류 모델 비교")
    say("═" * 84)
    say(f"평가: train 70 / validation 20 / test 10 (레시피 단위). validation 으로 하이퍼파라미터 선택 → "
        f"train+validation 재학습 → test 채점. test 를 바꿔 가며 {args.folds}번 반복.")
    say("지표: macro-F1 (주 지표) · 클래스별 F1 · AUC(적당 아님 vs 적당) · ECE(화면 확률 보정 정도, 작을수록 좋음)")
    if skipped:
        say(f"※ 설치되지 않아 건너뜀: {', '.join(skipped)}  →  pip install xgboost lightgbm")

    for fpath in files:
        z = np.load(fpath, allow_pickle=True)
        X = np.nan_to_num(z["X"].astype(float))
        y, groups = z["y"].astype(int), z["groups"]
        ko, lo_w, hi_w = [str(s) for s in z["info"]]
        say(f"\n── {ko} (표본 {len(y):,}건 · 레시피 {len(np.unique(groups)):,}개 · 특징 {X.shape[1]}개) ──")
        dist = [(y == c).mean() * 100 for c in CLASSES]
        say(f"  정답 분포  {lo_w} {dist[0]:.1f}% · 딱 적당 {dist[1]:.1f}% · {hi_w} {dist[2]:.1f}%")

        P_all = {n: np.zeros((len(y), 3)) for n in G}
        Pc_all = {n: np.zeros((len(y), 3)) for n in G}     # 사전 비율 보정한 확률 (웹 화면과 같은 방식)
        for fo, (dev, te) in enumerate(GroupKFold(n_splits=args.folds).split(X, y, groups)):
            log(f"{ko}: test 회차 {fo + 1}/{args.folds}")
            # 나머지 90% 를 train 70 / validation 20 (= 90% 의 2/9)
            tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=2 / 9, random_state=fo)
                              .split(X[dev], y[dev], groups[dev]))
            tr, va = dev[tr_i], dev[va_i]
            prior = np.array([(y[dev] == c).mean() for c in CLASSES])
            for name, grid in G.items():
                scores = [macro_f1(y[va], CLASSES[fit_proba(name, hp, X[tr], y[tr], X[va]).argmax(1)])
                          for hp in grid] if len(grid) > 1 else [0]
                best = grid[int(np.argmax(scores))]
                hp_rows.append({"바꾼 것": ko, "모델": name, "회차": fo + 1, **best,
                                "validation_macroF1": round(float(max(scores)), 4)})
                P = fit_proba(name, best, X[dev], y[dev], X[te])
                P_all[name][te] = P
                Pc = P * prior; Pc_all[name][te] = Pc / Pc.sum(1, keepdims=True)
                rows.append({"바꾼 것": ko, "모델": name, "회차": fo + 1,
                             "macro_F1": macro_f1(y[te], CLASSES[P.argmax(1)])})

        say(f"  {'모델':<14}{'macro-F1':>9} {'[95% CI]':<12}{lo_w[:5]:>7}{'적당':>6}{hi_w[:5]:>7}"
            f"{'AUC':>7}{'ECE':>7}   주로 고른 값")
        ug = np.unique(groups); idx_by = {g: np.where(groups == g)[0] for g in ug}
        rng = np.random.default_rng(0)
        boot = [np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))]) for _ in range(200)]
        res = {}
        for name in G:
            p = CLASSES[P_all[name].argmax(1)]
            mf = macro_f1(y, p)
            fs = f1_score(y, p, labels=CLASSES, average=None, zero_division=0)
            lo, hi = np.percentile([macro_f1(y[ii], p[ii]) for ii in boot], [2.5, 97.5])
            not_ok = (y != 0).astype(int)
            auc = roc_auc_score(not_ok, 1 - Pc_all[name][:, 1]) if 0 < not_ok.sum() < len(y) else np.nan
            Pc = Pc_all[name]
            e = ece(Pc.max(1), (CLASSES[Pc.argmax(1)] == y).astype(float))
            hps = pd.DataFrame([r for r in hp_rows if r["바꾼 것"] == ko and r["모델"] == name])
            keys = [c for c in hps.columns if c not in ("바꾼 것", "모델", "회차", "validation_macroF1")]
            def fmt(v):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return "없음"
                return str(int(v)) if float(v).is_integer() and abs(v) >= 1 else str(v)
            # 회차마다 고른 ‘조합’ 중 가장 많이 나온 것 (23단계가 SHAP 에 쓰는 값과 같음)
            mode = hps[keys].apply(lambda r: " · ".join(f"{k}={fmt(r[k])}" for k in keys), axis=1).mode()[0] if keys else ""
            res[name] = dict(f1=mf, lo=lo, hi=hi, auc=auc, ece=e, fs=fs)
            say(f"  {name:<14}{mf:>8.3f}  [{lo:.2f}–{hi:.2f}] {fs[0]:>6.2f}{fs[1]:>6.2f}{fs[2]:>7.2f}"
                f"{auc:>7.3f}{e:>7.3f}   {mode}")
        best = max(res, key=lambda n: res[n]["f1"])
        overlap = [n for n in res if n != best and res[n]["hi"] >= res[best]["lo"]]
        say(f"  → 1위: {best} ({res[best]['f1']:.3f}). 신뢰구간이 1위와 겹치는 모델: {', '.join(overlap) or '없음'}")
        summary.append((ko, res))
        mod = os.path.basename(fpath)[len("tc_data_"):-len(".npz")]
        for n, r in res.items():
            sum_rows.append({"mod": mod, "바꾼 것": ko, "모델": n, "macro_F1": round(r["f1"], 4),
                             "CI_lo": round(r["lo"], 4), "CI_hi": round(r["hi"], 4),
                             f"F1_부족": round(r["fs"][0], 4), "F1_적당": round(r["fs"][1], 4), "F1_과함": round(r["fs"][2], 4),
                             "AUC_적당아님": round(float(r["auc"]), 4), "ECE": round(r["ece"], 4)})

    names = list(G)
    say("\n" + "─" * 84)
    say("요약 (macro-F1)")
    say("  " + f"{'':<10}" + "".join(f"{n[:9]:>11}" for n in names))
    for ko, res in summary:
        say("  " + f"{ko:<10}" + "".join(f"{res[n]['f1']:>11.3f}" for n in names))

    pd.DataFrame(rows).to_csv("out/taste_models_eval.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(hp_rows).to_csv("out/taste_models_hp.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sum_rows).to_csv("out/taste_models_summary.csv", index=False, encoding="utf-8-sig")
    open("out/taste_models.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")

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
        fig, ax = plt.subplots(figsize=(10, 4))
        w = 0.8 / len(names)
        for j, n in enumerate(names):
            v = [r[n]["f1"] for _, r in summary]
            err = [[r[n]["f1"] - r[n]["lo"] for _, r in summary], [r[n]["hi"] - r[n]["f1"] for _, r in summary]]
            ax.bar(np.arange(len(summary)) + (j - (len(names) - 1) / 2) * w, v, w, yerr=err, capsize=2, label=n)
        ax.axhline(1 / 3, ls="--", c="gray", lw=1)
        ax.set_xticks(range(len(summary)), [s[0] for s in summary])
        ax.set_ylabel("macro-F1")
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig("out/fig_taste_models.png", dpi=150)
    except Exception as e:
        log(f"그림 생략: {e}")
    log("완료 → out/taste_models.txt")


if __name__ == "__main__":
    main()