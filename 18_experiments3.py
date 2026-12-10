"""
18단계: 3차 실험 — 빌려 온 맛 만족도로 "식이 제약 사용자에게 맛이 중요한가"를 다시 본다

16단계 E6(c)에서는 맛 만족도가 레시피마다 거의 같은 값(라벨 부족)이라 제대로 검증할 수 없었다.
17단계 R2에서 재료가 비슷한 레시피의 JAR 을 빌려 오면 레시피 간 차이가 생기고 실제 값과도 맞았다.
여기서는 그 방법으로 맛 만족도를 다시 만든 뒤 같은 분석을 한다.

  누수 방지  맛 만족도 · 행동 벡터 · 평균 별점은 모두 앞 시기(80%) 리뷰로만 만든다
  정답      뒤 시기에 실제로 고른 레시피(1) vs 인기 비례로 뽑은 안 고른 레시피(0)
  비교      식이 제약 언급 사용자(저염 · 저당 · 다이어트) vs 언급 안 한 사용자
            맛 만족도 = 그 사람 제약의 맛 축 (저염 → 짠맛, 저당 → 단맛, 다이어트 → 기름짐 · 촉촉함)
            언급 안 한 사용자는 같은 축을 써서 비교 (무작위로 축 배정)
  보고      맛 만족도 계수와 부트스트랩 95% 신뢰구간 · 맛 만족도를 뺐을 때 AUC 변화

출력  out/experiments3.txt ★
실행  python 18_experiments3.py   (10분 안팎)
"""

import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)


def _imp(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _imp("w2v13", "13_w2v_recommend.py")
E = _imp("exp16", "16_experiments.py")
log, bar = M.log, M.bar
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(str(s))


def smooth_taste(rec, rv_part, ingr, idx, k=50, m=10):
    """레시피별 '딱 적당' 비율: 자기 라벨 + 재료가 비슷한 라벨 레시피 k개를 사전분포로."""
    out = {}
    for a in M.TASTE_AXES:
        if a not in rv_part.columns:
            continue
        v = rv_part.dropna(subset=[a])
        if v.empty:
            continue
        n = v.groupby("recipe_id").size()
        k0 = (v[a] == 0).groupby(v["recipe_id"]).sum()
        ids = n.index[n.index.isin(idx.index)]
        L = idx[ids].to_numpy()
        nL, kL = n[ids].to_numpy(float), k0[ids].to_numpy(float)
        p0 = kL.sum() / nL.sum()
        VL = ingr[L]
        prior = np.full(len(rec), p0)
        step = max(500, int(2e7 // max(len(L), 1)))
        for s0 in range(0, len(rec), step):
            S = ingr[s0:s0 + step] @ VL.T
            top = np.argpartition(-S, min(k, S.shape[1] - 1), axis=1)[:, :k]
            ws = np.maximum(np.take_along_axis(S, top, 1), 0)
            num, den = (ws * kL[top]).sum(1), (ws * nL[top]).sum(1)
            prior[s0:s0 + step] = np.where(den > 0, num / np.maximum(den, 1e-9), p0)
        own_n = n.reindex(rec["id"]).fillna(0).to_numpy()
        own_k = k0.reindex(rec["id"]).fillna(0).to_numpy()
        out[a] = (own_k + prior * m) / (own_n + m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=40000, help="집단별 표본 상한")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--no-match", action="store_true", help="비교 집단의 활동량을 맞추지 않음 (예전 방식)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    T0 = time.time()
    rng = np.random.default_rng(args.seed)

    say("═" * 78)
    say("3차 실험 — 빌려 온 맛 만족도로 '식이 제약 사용자에게 맛이 중요한가' 재검증")
    say("═" * 78)
    rec, rv = M.load(0)
    if os.path.exists("out/recipe_vecs.npz"):
        z = np.load("out/recipe_vecs.npz")
        ingr = z["ingr"]
    else:
        _, ingr = M.train_ingredient(rec, 100, 10, args.seed)

    d = rv.dropna(subset=["date"])
    cut = d["date"].quantile(0.8)
    early, late = d[d["date"] <= cut], d[d["date"] > cut]
    say(f"기준 날짜 {cut.date()} · 앞 {len(early):,}건 · 뒤 {len(late):,}건")
    rec_e = M.recipe_stats(rec.copy(), early)
    log("[1/4] 앞 시기로 행동 벡터 학습")
    _, item_e, has_e, _ = M.train_item(rec_e, early, 100, 5, args.seed)
    Re = M.Recommender(rec_e, ingr, item_e, has_e, 0.5)
    log("[2/4] 앞 시기 라벨로 맛 만족도 빌려 오기")
    sm = smooth_taste(rec_e, early, ingr, Re.idx)
    for a, v in sm.items():
        say(f"  {M.TASTE_AXES[a][0]:<5} 빌려 온 '딱 적당' 비율  평균 {v.mean():.3f} · 표준편차 {v.std():.4f}"
            f" (기존 표준편차 {rec_e[f'jr_{a}'].std():.4f})")
    taste_by = {"저염": sm.get("salty"), "저당": sm.get("sweet"),
                "다이어트": np.mean([sm[a] for a in ("rich", "dryness") if a in sm], axis=0)}

    log("[3/4] 식이 제약 언급 사용자 찾기")
    txt = pd.read_csv("data/RAW_interactions.csv", usecols=["user_id", "review"])
    txt["review"] = txt["review"].fillna("").astype(str).str.lower()
    diet_users = {k: set(txt.loc[txt["review"].str.contains(rx, regex=True), "user_id"]) for k, rx in E.DEMAND.items()}
    del txt
    any_diet = set().union(*diet_users.values())

    hist_e = early.groupby("user_id")[["recipe_id", "rating"]].apply(lambda g: list(zip(g.recipe_id, g.rating)))
    late = late[late["user_id"].isin(hist_e.index) & late["recipe_id"].isin(Re.idx.index)]
    n_hist = hist_e.map(len)
    pool = np.flatnonzero(Re.pop > 0)
    pw = Re.pop[pool] / Re.pop[pool].sum()

    def build(sample, axis_of):
        X, y, uu = [], [], []
        for n_done, t in enumerate(sample.itertuples(index=False), 1):
            bar(n_done, len(sample), "특징 계산", 10000)
            rows, w = Re.rows(hist_e[t.user_id])
            if len(rows) == 0:
                continue
            tgt = int(Re.idx[t.recipe_id])
            neg = [n for n in rng.choice(pool, 5, p=pw) if n != tgt and n not in set(rows)][:1]
            if not neg:
                continue
            tv = taste_by[axis_of(t.user_id)]
            F = Re.features(rows, w, np.array([tgt, neg[0]]), tv)
            X += [F[0], F[1]]
            y += [1, 0]
            uu += [t.user_id, t.user_id]
        return np.array(X), np.array(y), np.array(uu)

    def fit(X, y, cols=None):
        cols = list(range(X.shape[1])) if cols is None else cols
        X = X[:, cols]
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1
        return M.fit_logistic((X - mu) / sd, y), mu, sd

    def cv_auc(X, y, te, cols=None):
        cols = list(range(X.shape[1])) if cols is None else cols
        b, mu, sd = fit(X[~te], y[~te], cols)
        return M.auc(((X[te][:, cols] - mu) / sd) @ b[1:], y[te])

    def analyze(X, y, uu, title):
        b, *_ = fit(X, y)
        us = np.unique(uu)
        pos = {u: np.flatnonzero(uu == u) for u in us}
        bs = []
        for _ in range(args.boot):
            pick = rng.choice(us, len(us), replace=True)
            ii = np.concatenate([pos[u] for u in pick])
            bs.append(fit(X[ii], y[ii])[0][4])
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        te = np.isin(uu, rng.choice(us, max(1, len(us) // 5), replace=False))   # 같은 분할로 비교
        a_all = cv_auc(X, y, te)
        a_wo = cv_auc(X, y, te, [0, 1, 2, 4])
        say(f"  {title:<22} 표본 {len(y):>7,} · AUC {a_all:.3f} · 맛 만족도 계수 {b[4]:+.3f} [95% {lo:+.3f}, {hi:+.3f}]"
            f" · 빼면 AUC {a_wo - a_all:+.4f}")
        say(f"  {'':<22} 재료 {b[1]:+.3f} · 행동 {b[2]:+.3f} · 행동벡터있음 {b[3]:+.3f} · 별점 {b[5]:+.3f}")
        return b[4], lo, hi

    def interaction(X1, y1, u1, X2, y2, u2):
        """두 집단을 합쳐 '제약 사용자 × 맛 만족도' 상호작용을 직접 검정.
        모형: logit = Σ b·Z + g·(집단) + Σ c·(Z × 집단)   (Z = 두 집단을 합쳐 표준화한 특징)
        c[맛 만족도] = 제약 사용자에서 맛 만족도 기울기가 얼마나 더 큰가.
        신뢰구간: 사용자 단위 부트스트랩 (두 집단 각각에서 사용자를 복원추출)."""
        X = np.vstack([X1, X2])
        y = np.concatenate([y1, y2])
        g = np.concatenate([np.ones(len(y1)), np.zeros(len(y2))])
        uu = np.concatenate([np.char.add("d", u1.astype(str)), np.char.add("o", u2.astype(str))])
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1
        Z = (X - mu) / sd
        D = np.hstack([Z, g[:, None], Z * g[:, None]])
        ti = Z.shape[1] + 1 + 3                       # 상호작용 블록 안의 '맛 만족도' (특징 3번)
        est = M.fit_logistic(D, y)[1 + ti]
        pos = {}
        for i, u in enumerate(uu):
            pos.setdefault(u, []).append(i)
        pos = {u: np.array(v) for u, v in pos.items()}
        ud = [u for u in pos if u.startswith("d")]
        uo = [u for u in pos if u.startswith("o")]
        bs = []
        for _ in range(args.boot):
            pick = list(rng.choice(ud, len(ud), replace=True)) + list(rng.choice(uo, len(uo), replace=True))
            ii = np.concatenate([pos[u] for u in pick])
            bs.append(M.fit_logistic(D[ii], y[ii])[1 + ti])
        bs = np.array(bs)
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        say(f"  상호작용 검정 (제약 사용자 × 맛 만족도)  {est:+.3f} [95% {lo:+.3f}, {hi:+.3f}] · 부트스트랩 p ≈ {max(p, 1 / args.boot):.3f}"
            f" → {'유의: 제약 사용자에게 맛 만족도 기울기가 더 큼' if lo > 0 else ('유의: 더 작음' if hi < 0 else '유의하지 않음')}")
        return est, lo, hi, p

    log("[4/4] 집단별 로지스틱 회귀")
    say("\n── 맛 만족도 계수: 식이 제약 사용자 vs 그 외 (정답 = 고른 레시피 vs 안 고른 레시피) ──")
    rows_ = []
    for k in ("저염", "저당", "다이어트"):
        if taste_by.get(k) is None:
            continue
        say(f"\n[{k}] 맛 축 = {', '.join(M.TASTE_AXES[a][0] for a in ({'저염': ['salty'], '저당': ['sweet'], '다이어트': ['rich', 'dryness']}[k]))}")
        diet_late = late[late["user_id"].isin(diet_users[k])]
        other_late = late[~late["user_id"].isin(any_diet)]
        if args.no_match:
            s1 = diet_late.sample(min(args.samples, len(diet_late)), random_state=args.seed)
            s2 = other_late.sample(min(len(s1), len(other_late)), random_state=args.seed)
        else:
            # 활동량 맞추기 (양쪽 모두): 앞 시기 리뷰 수를 로그 구간으로 나누고,
            # 구간마다 두 집단에서 '적은 쪽 개수'만큼씩 뽑는다 → 두 집단의 활동량 분포가 같아진다.
            # (제약 사용자는 리뷰를 수백 개 쓴 헤비 유저가 많고, 그런 비교 사용자는 드물어서 한쪽만 맞추면 안 맞는다)
            act1 = diet_late["user_id"].map(n_hist).to_numpy()
            act2 = other_late["user_id"].map(n_hist).to_numpy()
            edges = np.unique(np.round(np.logspace(0, np.log10(max(act1.max(), act2.max()) + 1), 25)))
            b1 = np.searchsorted(edges, act1, side="right")
            b2 = np.searchsorted(edges, act2, side="right")
            c1, c2 = pd.Series(b1).value_counts(), pd.Series(b2).value_counts()
            both = c1.index.intersection(c2.index)
            take = pd.concat([c1[both], c2[both]], axis=1).min(axis=1)
            scale = min(1.0, args.samples / max(take.sum(), 1))
            p1, p2 = [], []
            for b, nb in take.items():
                nb = max(1, int(nb * scale))
                p1.append(rng.choice(np.flatnonzero(b1 == b), nb, replace=False))
                p2.append(rng.choice(np.flatnonzero(b2 == b), nb, replace=False))
            s1 = diet_late.iloc[np.concatenate(p1)]
            s2 = other_late.iloc[np.concatenate(p2)]
            say(f"  활동량(앞 시기 리뷰 수) 중앙값  원래 제약 {np.median(act1):.0f} · 비교 {np.median(act2):.0f}"
                f" → 맞춘 뒤 제약 {s1['user_id'].map(n_hist).median():.0f} · 비교 {s2['user_id'].map(n_hist).median():.0f}"
                f"  (각 {len(s1):,}건 · 제약 사용자 {s1['user_id'].nunique():,}명 · 비교 {s2['user_id'].nunique():,}명)")
        X1, y1, u1 = build(s1, lambda u, k=k: k)
        r1 = analyze(X1, y1, u1, f"{k} 언급 사용자" + ("" if args.no_match else "(맞춤)"))
        X2, y2, u2 = build(s2, lambda u, k=k: k)
        r2 = analyze(X2, y2, u2, "식이 언급 없음(활동량 맞춤)" if not args.no_match else "식이 언급 없는 사용자")
        rows_.append({"제약": k, "제약사용자_계수": r1[0], "제약사용자_lo": r1[1], "제약사용자_hi": r1[2],
                      "그외_계수": r2[0], "그외_lo": r2[1], "그외_hi": r2[2]})
        diff = "제약 사용자가 더 큼" if r1[1] > r2[2] else ("그 외가 더 큼" if r2[1] > r1[2] else "신뢰구간 겹침")
        say(f"  → {diff}")
        ia = interaction(X1, y1, u1, X2, y2, u2)
        rows_[-1].update({"상호작용": ia[0], "상호작용_lo": ia[1], "상호작용_hi": ia[2], "상호작용_p": ia[3]})
    pd.DataFrame(rows_).to_csv("out/exp3_diet_taste.csv", index=False, encoding="utf-8-sig")
    say("\n해석 가이드: 계수 > 0 이고 신뢰구간이 0을 포함하지 않으면 '맛 만족도가 높은 레시피를 더 고른다'.")
    say("            상호작용 검정은 두 집단 기울기 차이를 직접 본다. 신뢰구간 두 개가 겹쳐도 차이는 유의할 수 있다.")
    say("            제약 사용자 계수가 그 외보다 크면 '제약 사용자에게 맛 만족도 정보가 더 중요하다'.")
    say(f"\n소요 {(time.time() - T0) / 60:.1f}분")
    with open("out/experiments3.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("\n→ out/experiments3.txt")


if __name__ == "__main__":
    main()