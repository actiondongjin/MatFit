"""
17단계: 2차 실험 — 16단계에서 드러난 두 문제를 고친다

  R1 전체 순위에서 무너지는 문제
     16단계 E3: 23만 개 전체에서 순위를 매기면 Word2Vec 계열이 거의 0 (리뷰 없는 비주류 레시피를 추천)
     → 취향 점수 + λ × 인기도(log 리뷰 수) 로 섞고, λ · 혼합 비율은 평가 사용자 절반(조정용)으로만 고른다
     → 나머지 절반(보고용)에서 표본 평가 · 전체 순위 · '리뷰 3건 이상 레시피만' 전체 순위로 확인
       (실제 서비스는 검색어 + 식이 제약으로 후보를 먼저 거르므로 '전체 23만 개'보다 후보가 작다)
  R2 레시피 맛 만족도가 비어 있는 문제
     16단계 E1: 짠맛 라벨 3건 이상 레시피가 406개뿐 → 대부분 전체 평균값
     → 재료가 비슷한 레시피들의 JAR 로 빌려 오기 (재료 벡터 kNN, 라벨 수 가중)
     → 라벨 3건 이상 레시피에서 자기 라벨을 가리고 예측해 실제 '딱 적당' 비율과 비교

입력  13번 결과 out/recipe_vecs.npz (없으면 다시 학습) · out/labeled_rule.csv
출력  out/experiments2.txt ★ · out/exp2_*.csv · out/taste_smoothed.csv (레시피별 빌려 온 맛 만족도)
실행  python 17_experiments2.py        (10분 안팎)
"""

import argparse
import importlib.util
import math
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
log, bar, zscore = M.log, M.bar, M.zscore
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(str(s))


def head(t):
    say("\n" + "═" * 78)
    say(t)
    say("═" * 78)


def ndcg1(rank, k):
    return 1 / math.log2(rank + 2) if rank < k else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-users", type=int, default=5000)
    ap.add_argument("--full-users", type=int, default=800)
    ap.add_argument("--neg", type=int, default=99)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--knn", type=int, default=50)
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()
    only = set(x.strip().upper() for x in args.only.split(",") if x.strip())
    run = lambda e: not only or e in only
    T0 = time.time()

    head("2차 실험 (17_experiments2.py)")
    rec, rv = M.load(0)
    train, test = M.split_last_out(rv, args.eval_users, 5, args.seed)
    rec = M.recipe_stats(rec, train)
    z = np.load("out/recipe_vecs.npz") if os.path.exists("out/recipe_vecs.npz") else None
    if z is not None and len(z["ids"]) == len(rec) and (z["ids"] == rec["id"].to_numpy()).all():
        ingr, item, has = z["ingr"], z["item"], z["has_item"]
        log("   out/recipe_vecs.npz 재사용")
    else:
        _, ingr = M.train_ingredient(rec, 100, 10, args.seed)
        _, item, has, _ = M.train_item(rec, train, 100, 10, args.seed)
    R = M.Recommender(rec, ingr, item, has, 0.5)
    pop = R.pop.astype(float)
    logpop = np.log1p(pop)

    # ══ R1 ══
    if run("R1"):
        head("R1 · 취향 + λ × 인기도 — 조정용 / 보고용 사용자를 나눠서")
        hist = {u: g for u, g in train.groupby("user_id")}
        users = []
        for t in test.itertuples(index=False):
            g = hist.get(t.user_id)
            if g is None or t.recipe_id not in R.idx.index:
                continue
            g = g[g["recipe_id"].isin(R.idx.index)]
            if len(g):
                users.append((t.user_id, int(R.idx[t.recipe_id]), R.idx[g["recipe_id"]].to_numpy(), g["rating"].to_numpy()))
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(users))
        tune = [users[i] for i in perm[: len(users) // 2]]
        rep = [users[i] for i in perm[len(users) // 2:]]
        say(f"조정용 {len(tune):,}명 · 보고용 {len(rep):,}명")

        log("[R1] 베이스라인 준비 (PureSVD · TF-IDF)")
        B = E.Baselines(R, train)
        pool = np.flatnonzero(R.pop > 0)
        pw = pop[pool] / pop[pool].sum()

        def w_of(r):
            r = np.asarray(r, float)
            return np.where(r > 0, r - 3, 1.0)

        def taste_scores(rows, ratings, c, wi):
            """후보 c 에 대한 재료 · 행동 코사인 (표준화 전 원값)."""
            w = w_of(ratings)
            p = R.profile(R.ingr, rows, w)
            ci = R.ingr[c] @ p if p is not None else np.zeros(len(c))
            keep = R.has[rows]
            q = R.profile(R.item, rows[keep], w[keep])
            ct = R.item[c] @ q if q is not None else np.zeros(len(c))
            return ci, ct, R.has[c]

        def combo(ci, ct, hs, wi, lam, lp):
            zi = zscore(ci)
            zt = np.zeros(len(ci))
            if hs.sum() > 1:
                zt[hs] = zscore(ct[hs])
            return (1 - wi) * zi + wi * zt + lam * zscore(lp)

        # 조정: 어려운 시험 + 쉬운 시험 평균 Hit@10 이 가장 높은 (혼합 비율, λ)
        grid_w = [0.0, 0.25, 0.5]
        grid_l = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
        log("[R1] 조정용 사용자로 (혼합 비율, λ) 격자 탐색")
        cands = []
        for u, tgt, rows, ratings in tune:
            cs = []
            for mode in ("쉬운", "어려운"):
                neg = rng.choice(pool, args.neg + len(rows) + 20, replace=False, p=None if mode == "쉬운" else pw)
                neg = np.setdiff1d(neg, np.append(rows, tgt))
                cs.append(np.append(tgt, rng.permutation(neg)[:args.neg]))
            cands.append(cs)
        table = {}
        for (u, tgt, rows, ratings), cs in zip(tune, cands):
            for mi, c in enumerate(cs):
                ci, ct, hs = taste_scores(rows, ratings, c, 0.5)
                for wi in grid_w:
                    for lam in grid_l:
                        s = combo(ci, ct, hs, wi, lam, logpop[c])
                        table.setdefault((mi, wi, lam), []).append(int((s > s[0]).sum()) < 10)
        say("  조정용 Hit@10 (쉬운 / 어려운)")
        say("  " + f"{'혼합 \\ λ':<10}" + "".join(f"{l:>14}" for l in grid_l))
        best, best_v = None, -1
        for wi in grid_w:
            line = []
            for lam in grid_l:
                e_, h_ = np.mean(table[(0, wi, lam)]), np.mean(table[(1, wi, lam)])
                line.append(f"{e_:.3f}/{h_:.3f}")
                if (e_ + h_) / 2 > best_v:
                    best, best_v = (wi, lam), (e_ + h_) / 2
            say(f"  행동 {int(wi * 100):>3}%  " + "".join(f"{x:>14}" for x in line))
        wi_b, lam_b = best
        say(f"  → 선택: 행동 {int(wi_b * 100)}% · λ = {lam_b} (두 시험 평균이 가장 높음)")

        # 보고용: 표본 평가
        log("[R1] 보고용 사용자 평가")
        methods = ["인기순", "PureSVD", "TF-IDF 재료", "W2V 혼합(기존 50%)", "취향+인기 (선택)", "TF-IDF+인기"]
        res = {}
        for u, tgt, rows, ratings in rep:
            w = w_of(ratings)
            s_svd = B.puresvd(rows)
            s_tf = B.tfidf(rows, w)
            for mi, mode in enumerate(("쉬운", "어려운")):
                neg = rng.choice(pool, args.neg + len(rows) + 20, replace=False, p=None if mode == "쉬운" else pw)
                neg = np.setdiff1d(neg, np.append(rows, tgt))
                c = np.append(tgt, rng.permutation(neg)[:args.neg])
                ci, ct, hs = taste_scores(rows, ratings, c, 0.5)
                sc = {"인기순": pop[c], "PureSVD": s_svd[c], "TF-IDF 재료": s_tf[c],
                      "W2V 혼합(기존 50%)": combo(ci, ct, hs, 0.5, 0.0, logpop[c]),
                      "취향+인기 (선택)": combo(ci, ct, hs, wi_b, lam_b, logpop[c]),
                      "TF-IDF+인기": zscore(s_tf[c]) + lam_b * zscore(logpop[c])}
                for k, s in sc.items():
                    s = np.asarray(s, float) + rng.random(len(s)) * 1e-9
                    rank = int((s > s[0]).sum())
                    res.setdefault((mode, k), []).append((rank < 10, ndcg1(rank, 10)))
        say(f"\n  보고용 표본 평가 ({len(rep):,}명)")
        say(f"  {'방법':<18}{'쉬운 Hit':>10}{'쉬운 NDCG':>11}{'어려운 Hit':>12}{'어려운 NDCG':>13}")
        rows_ = []
        for k in methods:
            e_, h_ = np.array(res[("쉬운", k)]), np.array(res[("어려운", k)])
            rows_.append({"방법": k, "쉬운_Hit10": e_[:, 0].mean(), "쉬운_NDCG10": e_[:, 1].mean(),
                          "어려운_Hit10": h_[:, 0].mean(), "어려운_NDCG10": h_[:, 1].mean()})
            say(f"  {k:<18}{e_[:, 0].mean():>10.3f}{e_[:, 1].mean():>11.3f}{h_[:, 0].mean():>12.3f}{h_[:, 1].mean():>13.3f}")
        # 신뢰구간: 선택 모델 − 인기순 / − PureSVD
        for other in ("인기순", "PureSVD", "W2V 혼합(기존 50%)"):
            for mode in ("쉬운", "어려운"):
                dlt = np.array([a[0] for a in res[(mode, "취향+인기 (선택)")]], float) - \
                      np.array([a[0] for a in res[(mode, other)]], float)
                m_, lo, hi = E.boot_ci(dlt)
                say(f"    취향+인기 − {other:<16} {mode} {m_:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    f" {'유의' if lo > 0 or hi < 0 else '차이 없음'}")
        pd.DataFrame(rows_).to_csv("out/exp2_R1_sampled.csv", index=False, encoding="utf-8-sig")

        # 보고용: 전체 순위 (후보 풀 3가지)
        sel = rep[: args.full_users]
        pools = {"전체 23만": np.ones(len(rec), bool), "리뷰 3건 이상": R.pop >= 3, "리뷰 10건 이상": R.pop >= 10}
        log(f"[R1] 전체 순위 평가 {len(sel):,}명 × 후보 풀 {len(pools)}가지")
        allc = np.arange(len(rec))
        full = []
        tops = {}
        for n_done, (u, tgt, rows, ratings) in enumerate(sel, 1):
            bar(n_done, len(sel), "전체 순위", 200)
            w = w_of(ratings)
            ci, ct, hs = taste_scores(rows, ratings, allc, 0.5)
            S = {"인기순": pop.copy(), "PureSVD": B.puresvd(rows), "TF-IDF 재료": B.tfidf(rows, w),
                 "W2V 혼합(기존 50%)": None, "취향+인기 (선택)": None}
            for pname, pmask in pools.items():
                if not pmask[tgt]:
                    continue
                idx = np.flatnonzero(pmask)
                pos_t = np.searchsorted(idx, tgt)
                hist_mask = np.isin(idx, rows)
                for k in ["인기순", "PureSVD", "TF-IDF 재료", "W2V 혼합(기존 50%)", "취향+인기 (선택)"]:
                    if k == "W2V 혼합(기존 50%)":
                        s = combo(ci[idx], ct[idx], hs[idx], 0.5, 0.0, logpop[idx])
                    elif k == "취향+인기 (선택)":
                        s = combo(ci[idx], ct[idx], hs[idx], wi_b, lam_b, logpop[idx])
                    else:
                        s = np.asarray(S[k][idx], float).copy()
                    s = s.astype(float)
                    s[hist_mask] = -np.inf
                    rank = int((s > s[pos_t]).sum())
                    full.append({"풀": pname, "방법": k, "rank": rank, "n": len(idx)})
                    top = idx[np.argpartition(-s, 10)[:10]]
                    tops.setdefault((pname, k), []).append(top)
        F = pd.DataFrame(full)
        say(f"\n  보고용 전체 순위 ({len(sel):,}명 중 정답이 그 풀에 있는 사용자)")
        say(f"  {'풀':<12}{'방법':<18}{'Hit@10':>8}{'Hit@50':>8}{'NDCG@10':>9}{'MRR':>8}{'커버리지':>9}{'추천 logpop':>11}")
        rows_ = []
        for pname, pmask in pools.items():
            for k in ["인기순", "PureSVD", "TF-IDF 재료", "W2V 혼합(기존 50%)", "취향+인기 (선택)"]:
                f = F[(F["풀"] == pname) & (F["방법"] == k)]
                if f.empty:
                    continue
                h10, h50 = (f["rank"] < 10).mean(), (f["rank"] < 50).mean()
                nd = np.mean([ndcg1(r, 10) for r in f["rank"]])
                mrr = np.mean(1 / (f["rank"] + 1))
                tp = tops[(pname, k)]
                cov = len(np.unique(np.concatenate(tp))) / pmask.sum()
                lp = np.mean([logpop[t].mean() for t in tp])
                rows_.append({"풀": pname, "방법": k, "사용자": len(f), "Hit10": h10, "Hit50": h50, "NDCG10": nd,
                              "MRR": mrr, "커버리지": cov, "추천logpop": lp})
                say(f"  {pname:<12}{k:<18}{h10:>8.3f}{h50:>8.3f}{nd:>9.3f}{mrr:>8.4f}{cov * 100:>8.2f}%{lp:>11.2f}")
            say("")
        pd.DataFrame(rows_).to_csv("out/exp2_R1_full.csv", index=False, encoding="utf-8-sig")

    # ══ R2 ══
    if run("R2"):
        head(f"R2 · 맛 만족도 빌려 오기: 재료가 비슷한 레시피 {args.knn}개의 JAR")
        out_cols = {"recipe_id": rec["id"].to_numpy()}
        rows_ = []
        for a, (ko, lo_w, hi_w) in M.TASTE_AXES.items():
            if a not in rv.columns:
                continue
            v = rv.dropna(subset=[a])
            g = v.groupby("recipe_id")[a]
            n = g.size()
            k0 = (v[a] == 0).groupby(v["recipe_id"]).sum()
            lab_ids = n.index[n.index.isin(R.idx.index)]
            L = R.idx[lab_ids].to_numpy()
            nL = n[lab_ids].to_numpy().astype(float)
            kL = k0[lab_ids].to_numpy().astype(float)
            p0 = kL.sum() / nL.sum()
            ev = np.flatnonzero(nL >= 3)
            if len(ev) < 30:
                continue
            log(f"[R2] {ko}: 라벨 레시피 {len(L):,} · 평가 {len(ev):,}")
            VL = R.ingr[L]
            preds_knn, preds_glob, actual, preds_mix = [], [], [], []
            for j in ev:
                sims = VL @ VL[j]
                sims[j] = -np.inf
                top = np.argpartition(-sims, args.knn)[:args.knn]
                ws = np.maximum(sims[top], 0)
                num, den = (ws * kL[top]).sum(), (ws * nL[top]).sum()
                pk = num / den if den > 0 else p0
                preds_knn.append(pk)
                preds_glob.append(p0)
                actual.append(kL[j] / nL[j])
            actual, preds_knn = np.array(actual), np.array(preds_knn)
            mae_g = np.abs(actual - p0).mean()
            mae_k = np.abs(actual - preds_knn).mean()
            rho = pd.Series(preds_knn).rank().corr(pd.Series(actual).rank())
            # 무작위 이웃과 비교 (재료 유사도가 정말 정보를 주는가)
            rng = np.random.default_rng(args.seed)
            pr_rand = []
            for j in ev:
                top = rng.choice(len(L), args.knn, replace=False)
                pr_rand.append(kL[top].sum() / max(nL[top].sum(), 1))
            rho_r = pd.Series(pr_rand).rank().corr(pd.Series(actual).rank())
            say(f"  {ko:<5} 평가 레시피 {len(ev):>5,} · MAE 전체평균 {mae_g:.3f} → 재료 이웃 {mae_k:.3f} · "
                f"스피어만 ρ 재료 이웃 {rho:+.3f} (무작위 이웃 {rho_r:+.3f})")
            rows_.append({"축": ko, "평가": len(ev), "MAE_전체평균": mae_g, "MAE_재료이웃": mae_k,
                          "rho_재료이웃": rho, "rho_무작위이웃": rho_r})

            # 모든 레시피에 빌려 온 값 계산 (자기 라벨 + 이웃을 사전분포로)
            log(f"[R2] {ko}: 전체 레시피에 이웃 기반 사전값 계산")
            prior = np.full(len(rec), p0)
            step = max(500, int(2e7 // max(len(L), 1)))   # 메모리 약 80MB 단위
            for s0 in range(0, len(rec), step):
                Q = R.ingr[s0:s0 + step]
                S = Q @ VL.T
                top = np.argpartition(-S, args.knn, axis=1)[:, :args.knn]
                ws = np.maximum(np.take_along_axis(S, top, 1), 0)
                num = (ws * kL[top]).sum(1)
                den = (ws * nL[top]).sum(1)
                prior[s0:s0 + step] = np.where(den > 0, num / np.maximum(den, 1e-9), p0)
            own_n = n.reindex(rec["id"]).fillna(0).to_numpy()
            own_k = k0.reindex(rec["id"]).fillna(0).to_numpy()
            m_ = 10
            post = (own_k + prior * m_) / (own_n + m_)
            old = rec[f"jr_{a}"].to_numpy() if f"jr_{a}" in rec else np.full(len(rec), p0)
            say(f"        레시피 간 차이(표준편차) 기존 {old.std():.4f} → 이웃 사전값 {post.std():.4f}")
            out_cols[f"jr_{a}"] = post.round(4)
        if rows_:
            pd.DataFrame(rows_).to_csv("out/exp2_R2_taste.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(out_cols).to_csv("out/taste_smoothed.csv", index=False, encoding="utf-8-sig")
            say("  → out/taste_smoothed.csv (레시피별 빌려 온 '딱 적당' 비율, 추천에 바로 쓸 수 있음)")

    say(f"\n소요 {(time.time() - T0) / 60:.1f}분")
    with open("out/experiments2.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("\n→ out/experiments2.txt")


if __name__ == "__main__":
    main()