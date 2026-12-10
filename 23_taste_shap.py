"""
23단계: 맛 변화 예측 — 1위 모델을 SHAP 으로 해석

피드백: “성능이 제일 좋은 모델의 해석력을 들여다봐라. 재료마다 값이 달라지니 그걸로 해석해라. SHAP 같은 걸 써라.”
  → 21단계는 성능이 낮은 순서형 로지스틱 계수로 해석했다.
    여기서는 22단계에서 1위를 한 트리 모델(XGBoost · LightGBM · 그래디언트 부스팅 · 랜덤 포레스트 중)을
    그대로 SHAP 으로 해석한다.

SHAP 값이란
  한 리뷰의 예측(예: ‘여전히 짜다’ 쪽 점수)을 “평균 + 특징별 기여”로 정확히 나눠 준 값.
  + 면 그 특징 때문에 그 클래스 쪽으로 밀렸고, − 면 반대.
  (XGBoost · LightGBM · 그래디언트 부스팅은 log-odds 단위, 랜덤 포레스트는 확률 단위: +0.05 = 확률 +5%p)
  모델은 트리 모델 중 세 경우 평균 macro-F1 이 가장 높은 것 하나로 통일 (--model 로 직접 지정 가능)

출력 (바꾼 것마다)
  out/taste_shap.txt                 ★ 요약 (이 파일을 보내주면 됨)
  out/taste_shap_<mod>.csv           특징별 중요도 · 방향 · 순서형 계수와 비교
  out/taste_shap_ing_<mod>.csv       재료별 효과: 그 재료가 있을 때 과함 / 부족 쪽으로 얼마나 미나
  out/fig_shap_<mod>_beeswarm.png    과함 쪽 SHAP 분포 (점 하나 = 리뷰 하나, 색 = 특징 값)
  out/fig_shap_<mod>_bar.png         특징 중요도 (과함 · 부족 쪽)
  out/fig_shap_<mod>_waterfall.png   레시피 하나의 예측을 특징별로 쪼갠 그림

실행  python 23_taste_shap.py                    (22단계 결과로 1위 트리 모델 자동 선택)
      python 23_taste_shap.py --model XGBoost    (모델 직접 지정)
필요  pip install shap xgboost lightgbm
"""

import argparse
import ast
import glob
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
CLASSES = np.array([-1, 0, 1])
TREES = ["XGBoost", "LightGBM", "그래디언트 부스팅", "랜덤 포레스트"]

import importlib.util as _u
_s = _u.spec_from_file_location("tm", "22_taste_models.py"); tm = _u.module_from_spec(_s); _s.loader.exec_module(tm)


def log(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def ko_ing_map():
    """web_server.py 의 한글 재료 사전 (ING_KO) 을 서버를 띄우지 않고 읽음."""
    try:
        tree = ast.parse(open("web_server.py", encoding="utf-8").read())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "ING_KO" for t in node.targets):
                return ast.literal_eval(node.value)
    except Exception:
        pass
    return {}


ING_KO = ko_ing_map()
NUT_KO = {"sodium %DV": "나트륨 %DV", "sugar %DV": "당류 %DV", "fat %DV": "지방 %DV"}


def ko_of(e):
    """영어 재료 이름 → 한글 (단수로 통일된 이름이면 복수형으로도 찾아봄)"""
    for c in (e, e + "s", e + "es", e[:-1] + "ies" if e.endswith("y") else None):
        if c and c in ING_KO:
            return ING_KO[c]
    return None


def disp(n):
    if n.startswith("재료:"):
        e = n[3:]
        k = ko_of(e)
        return f"{k}({e})" if k else e
    return NUT_KO.get(n, n)


def pick_model(mod, forced):
    """트리 모델 중 세 경우(지방 · 소금 · 설탕) 평균 macro-F1 이 가장 높은 모델 하나로 통일.
    트리 모델끼리는 신뢰구간이 거의 겹쳐서, 경우마다 다른 모델을 쓰면 해석 단위만 섞이고 얻는 게 없음."""
    if forced:
        return forced, "직접 지정"
    try:
        s = pd.read_csv("out/taste_models_summary.csv")
        t = s[s["모델"].isin(TREES)]
        name = t.groupby("모델")["macro_F1"].mean().idxmax()
        m = s[s["mod"] == mod].sort_values("macro_F1", ascending=False)
        top = m.iloc[0]
        me = m[m["모델"] == name].iloc[0]
        if top["모델"] == name:
            why = f"이 경우 1위, macro-F1 {me['macro_F1']:.3f}"
        else:
            tie = "신뢰구간 겹침 → 공동 1위" if me["CI_hi"] >= top["CI_lo"] else "1위보다 낮음"
            why = f"이 경우 1위는 {top['모델']} {top['macro_F1']:.3f}, 이 모델 {me['macro_F1']:.3f} ({tie})"
        return name, f"트리 모델 중 세 경우 평균 1위 · {why}"
    except Exception:
        return ("XGBoost" if tm.xgb is not None else "그래디언트 부스팅"), "22단계 결과 없음 → 기본값"


def pick_hp(mod, ko, name):
    """22단계에서 회차마다 고른 값 중 가장 많이 나온 조합."""
    G = tm.grids(False)[name]
    try:
        h = pd.read_csv("out/taste_models_hp.csv")
        h = h[(h["바꾼 것"] == ko) & (h["모델"] == name)]
        keys = list(G[0])
        combo = h[keys].astype(str).agg("|".join, axis=1).mode()[0].split("|")
        hp = {}
        for k, v in zip(keys, combo):
            if v in ("nan", "None", ""):
                hp[k] = None
            else:
                hp[k] = int(float(v)) if k in ("depth", "iter", "n", "leaves", "leaf") else float(v)
        return hp
    except Exception:
        return G[len(G) // 2]


def shap_values(model, name, X):
    import shap
    k = len(model.classes_)
    if name == "그래디언트 부스팅":
        # sklearn HistGB 는 TreeExplainer 지원이 버전마다 달라서, 실패하면 모델에 구애받지 않는 방법으로
        try:
            ex = shap.TreeExplainer(model)
            sv, base = ex.shap_values(X), ex.expected_value
        except Exception:
            bg = shap.sample(X, 100, random_state=0)
            f = lambda Z: np.log(np.clip(model.predict_proba(Z), 1e-9, 1))
            ex = shap.PermutationExplainer(f, bg)
            e = ex(X, max_evals=2 * X.shape[1] + 1, silent=True)
            sv, base = e.values, e.base_values[0]
    else:
        ex = shap.TreeExplainer(model)
        sv, base = ex.shap_values(X), ex.expected_value
    sv = np.asarray(sv)
    if isinstance(sv, list) or (sv.ndim == 3 and sv.shape[0] == k and sv.shape[1] == len(X)):
        sv = np.stack(list(sv), axis=-1)
    base = np.atleast_1d(np.asarray(base, float))
    if sv.ndim == 2:                       # 클래스가 2개뿐이면 한쪽 값만 나옴 → 반대쪽은 부호만 바꿈
        sv = np.stack([-sv, sv], axis=-1)
        base = np.array([-base[0], base[0]]) if len(base) == 1 else base
    return sv, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=TREES)
    args = ap.parse_args()
    try:
        import shap  # noqa
    except Exception:
        raise SystemExit("shap 이 없습니다 → pip install shap")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
        if any(f in x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False

    coef = pd.read_csv("out/taste_tune_coef.csv") if os.path.exists("out/taste_tune_coef.csv") else None
    rnames = {}
    if os.path.exists("data/RAW_recipes.csv"):
        r = pd.read_csv("data/RAW_recipes.csv", usecols=["name", "id"])
        rnames = dict(zip(r["id"], r["name"]))

    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(str(s))

    say("═" * 84)
    say("맛 변화 예측 — 1위 모델 SHAP 해석")
    say("═" * 84)
    say("SHAP 값: 예측을 ‘평균 + 특징별 기여’로 나눈 값. + 면 그 클래스 쪽으로 밀고, − 면 반대.")

    for fpath in sorted(glob.glob("out/tc_data_*.npz")):
        mod = os.path.basename(fpath)[len("tc_data_"):-len(".npz")]
        z = np.load(fpath, allow_pickle=True)
        X = np.nan_to_num(z["X"].astype(float))
        y, groups, names = z["y"].astype(int), z["groups"], [str(s) for s in z["names"]]
        ko, lo_w, hi_w = [str(s) for s in z["info"]]
        D = [disp(n) for n in names]
        ing_j = [j for j, n in enumerate(names) if n.startswith("재료:")]
        vec_lab = {}
        for j, n in enumerate(names):
            if n.startswith("재료벡터") and X[:, j].std() > 0:
                cs = np.array([np.corrcoef(X[:, j], X[:, i])[0, 1] if X[:, i].std() > 0 else 0 for i in ing_j])
                cs = np.nan_to_num(cs)
                pos = [names[ing_j[i]][3:] for i in np.argsort(-cs)[:3] if cs[i] > 0.1]
                neg = [names[ing_j[i]][3:] for i in np.argsort(cs)[:2] if cs[i] < -0.1]
                k_ = lambda e: ko_of(e) or e
                lab = "·".join(k_(e) for e in pos) + (f" / 반대: {'·'.join(k_(e) for e in neg)}" if neg else "")
                vec_lab[n] = lab
                D[j] = f"{n}({'·'.join(k_(e) for e in pos[:2])})" if pos else n

        name, why = pick_model(mod, args.model)
        hp = pick_hp(mod, ko, name)
        k = np.searchsorted(CLASSES, y)
        present = np.unique(k)
        m = tm.make(name, hp)
        m.fit(X, np.searchsorted(present, k), sample_weight=tm.class_weights(y))
        log(f"{ko}: {name} {hp} SHAP 계산")
        sv0, base0 = shap_values(m, name, X)
        # 열을 부족 · 적당 · 과함 순서로 맞춤 (없는 클래스는 0)
        S = np.zeros((len(X), X.shape[1], 3)); B = np.zeros(3)
        cls = present[np.asarray(m.classes_, int)]
        if sv0.shape[-1] == len(cls):
            S[:, :, cls] = sv0; B[cls] = base0[:len(cls)]
        else:  # 이진인데 2열로 만든 경우
            S[:, :, present[:2]] = sv0; B[present[:2]] = base0[:2]
        hi, lo = 2, 0

        say(f"\n── {ko} · 해석한 모델: {name} ({why}) · 하이퍼파라미터 {hp} ──")
        if vec_lab:
            say("  재료 벡터 축의 뜻 (그 축 값이 클수록 함께 들어 있는 재료):")
            for n, lab in vec_lab.items():
                say(f"    {n}: {lab or '뚜렷한 재료 없음'}")
        imp_hi, imp_lo = np.abs(S[:, :, hi]).mean(0), np.abs(S[:, :, lo]).mean(0)
        imp = np.abs(S).mean((0, 2))
        diff = S[:, :, hi] - S[:, :, lo]                        # 과함 쪽 − 부족 쪽 (순서형 계수와 같은 뜻)
        direc = np.array([np.corrcoef(X[:, j], diff[:, j])[0, 1] if X[:, j].std() > 0 else 0 for j in range(X.shape[1])])
        direc = np.nan_to_num(direc)

        tab = pd.DataFrame({"특징": names, "표시 이름": D, "중요도(전체 평균 |SHAP|)": imp.round(4),
                            f"중요도({hi_w})": imp_hi.round(4), f"중요도({lo_w})": imp_lo.round(4),
                            "방향(값↑ → +면 과함 쪽)": direc.round(3)})
        if coef is not None:
            c = coef[coef["바꾼 것"] == ko].set_index("특징")["계수(+면 과함 쪽)"]
            tab["순서형 계수"] = [c.get(n, np.nan) for n in names]
        tab = tab.sort_values("중요도(전체 평균 |SHAP|)", ascending=False)
        tab.to_csv(f"out/taste_shap_{mod}.csv", index=False, encoding="utf-8-sig")

        # 묶음별 중요도: 묶음 안 특징들의 SHAP 을 더한 뒤 평균 |값| (재료 벡터 8개처럼 하나하나는 해석이 어려운 것을 묶어서 봄)
        grp = {"원래 맛 (4)": [j for j, n in enumerate(names) if n.startswith("원래") or n.startswith("리뷰 수")],
               "영양 (3)": [j for j, n in enumerate(names) if n.endswith("%DV") or n in ("칼로리", "재료 수")],
               "재료 유무 (40)": [j for j, n in enumerate(names) if n.startswith("재료:")],
               "재료 벡터 (8)": [j for j, n in enumerate(names) if n.startswith("재료벡터")]}
        gi = {g: float(np.abs(S[:, js, :].sum(1)).mean()) for g, js in grp.items() if js}
        tot = sum(gi.values()) or 1
        say("  묶음별 중요도 (비율): " + " · ".join(f"{g} {v / tot * 100:.0f}%" for g, v in sorted(gi.items(), key=lambda t: -t[1])))
        say(f"  중요도 상위 10 (평균 |SHAP|, 방향: 값이 클수록 ↑{hi_w} / ↓{lo_w})")
        for _, r in tab.head(10).iterrows():
            arrow = f"↑{hi_w}" if r["방향(값↑ → +면 과함 쪽)"] > 0.05 else (f"↓{lo_w}" if r["방향(값↑ → +면 과함 쪽)"] < -0.05 else "방향 섞임")
            say(f"    {r['표시 이름']:<24} {r['중요도(전체 평균 |SHAP|)']:.3f}   {arrow}")

        if coef is not None:
            t = tab.head(15).dropna(subset=["순서형 계수"])
            t = t[(t["순서형 계수"].abs() > 0.005) & (t["방향(값↑ → +면 과함 쪽)"].abs() > 0.05)]
            agree = (np.sign(t["순서형 계수"]) == np.sign(t["방향(값↑ → +면 과함 쪽)"])).sum()
            say(f"  순서형 로지스틱 계수와 방향 일치: 상위 특징 {len(t)}개 중 {agree}개")
            dis = t[np.sign(t["순서형 계수"]) != np.sign(t["방향(값↑ → +면 과함 쪽)"])]
            if len(dis):
                say("    방향이 다른 특징: " + ", ".join(dis["표시 이름"].head(5)))

        # 재료별 효과: 그 재료가 있을 때 평균 SHAP − 없을 때 평균 SHAP
        ing = []
        for j, n in enumerate(names):
            if not n.startswith("재료:"):
                continue
            on = X[:, j] > 0.5
            if on.sum() < 15 or (~on).sum() < 15:
                continue
            ing.append({"바꾼 것": ko, "영어": n[3:], "재료": D[j], "있는 리뷰 수": int(on.sum()),
                        f"{hi_w} 쪽": round(float(S[on, j, hi].mean() - S[~on, j, hi].mean()), 4),
                        f"{lo_w} 쪽": round(float(S[on, j, lo].mean() - S[~on, j, lo].mean()), 4)})
        ing = pd.DataFrame(ing)
        if len(ing):
            ing["순효과(과함−부족)"] = ing[f"{hi_w} 쪽"] - ing[f"{lo_w} 쪽"]
            ing = ing.sort_values("순효과(과함−부족)", ascending=False)
            ing.to_csv(f"out/taste_shap_ing_{mod}.csv", index=False, encoding="utf-8-sig")
            say(f"  재료가 들어 있으면 → {hi_w} 쪽: " +
                ", ".join(f"{r['재료']} {r['순효과(과함−부족)']:+.3f}" for _, r in ing.head(5).iterrows()))
            say(f"  재료가 들어 있으면 → {lo_w} 쪽: " +
                ", ".join(f"{r['재료']} {r['순효과(과함−부족)']:+.3f}" for _, r in ing.tail(5).iloc[::-1].iterrows()))

        # 예시 레시피: 과함 예측 확률이 가장 높은 레시피 3개 (레시피 중복 제거)
        P = np.zeros((len(X), 3)); P[:, cls] = m.predict_proba(X)
        prior = np.array([(y == c).mean() for c in CLASSES]); Pc = P * prior; Pc /= Pc.sum(1, keepdims=True)
        seen, ex_idx = set(), []
        for i in np.argsort(-Pc[:, hi]):
            if groups[i] in seen:
                continue
            seen.add(groups[i]); ex_idx.append(i)
            if len(ex_idx) == 3:
                break
        say(f"  예시 — {hi_w} 확률이 높게 나온 레시피와 그 이유 (SHAP 상위 3)")
        for i in ex_idx:
            top = np.argsort(-S[i, :, hi])[:3]
            nm = rnames.get(groups[i], f"레시피 {groups[i]}")
            say(f"    {str(nm)[:40]:<40} {hi_w} {Pc[i, hi] * 100:4.0f}%  ← " +
                ", ".join(f"{D[j]} {S[i, j, hi]:+.2f}" for j in top))

        # ── 그림 ──
        import shap
        top = tab.index[:12]
        try:
            e = shap.Explanation(values=S[:, :, hi], base_values=np.full(len(X), B[hi]), data=X, feature_names=D)
            plt.figure()
            shap.plots.beeswarm(e, max_display=12, show=False)
            plt.title(f"{ko} · ‘{hi_w}’ 쪽 SHAP ({name})")
            plt.tight_layout(); plt.savefig(f"out/fig_shap_{mod}_beeswarm.png", dpi=150, bbox_inches="tight"); plt.close("all")
        except Exception as ex:
            log(f"beeswarm 생략: {ex}")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        yy = np.arange(len(top))[::-1]
        ax.barh(yy + 0.2, imp_hi[top], 0.4, label=hi_w, color="#c0504d")
        ax.barh(yy - 0.2, imp_lo[top], 0.4, label=lo_w, color="#4f81bd")
        ax.set_yticks(yy, [D[j] for j in top]); ax.set_xlabel("평균 |SHAP|")
        ax.set_title(f"{ko} · 특징 중요도 ({name})"); ax.legend()
        fig.tight_layout(); fig.savefig(f"out/fig_shap_{mod}_bar.png", dpi=150); plt.close(fig)
        try:
            i = ex_idx[0]
            e = shap.Explanation(values=S[i, :, hi], base_values=B[hi], data=X[i], feature_names=D)
            plt.figure()
            shap.plots.waterfall(e, max_display=10, show=False)
            plt.title(f"{str(rnames.get(groups[i], groups[i]))[:40]} · ‘{hi_w}’ 쪽")
            plt.tight_layout(); plt.savefig(f"out/fig_shap_{mod}_waterfall.png", dpi=150, bbox_inches="tight"); plt.close("all")
        except Exception as ex:
            log(f"waterfall 생략: {ex}")

    open("out/taste_shap.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    log("완료 → out/taste_shap.txt")


if __name__ == "__main__":
    main()