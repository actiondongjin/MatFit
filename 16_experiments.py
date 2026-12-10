"""
16단계: 방법론 실험 모음 — 한 번 돌리면 발표 · 보고서에 쓸 수치를 전부 뽑는다

  E1 라벨 품질      맛 축별 JAR 라벨이 얼마나 · 어떻게 붙었나 (레시피당 라벨 수, 값 분포)
  E2 추천 비교      베이스라인(인기 · 별점 · ItemKNN · PureSVD · TF-IDF) vs Word2Vec 계열
                    + 혼합 비율 · 취향 가중 방식(별점 / 균등 / 최근 가중) 비교   [표본 평가: 쉬운 · 어려운]
  E3 전체 순위 평가  오답 99개가 아니라 23만 개 전체에서 순위 (표본 평가의 낙관 편향 확인)
                    + 다양성: 추천에 등장한 레시피 비율 · 추천의 평균 인기도
  E4 구간 분석      기록 길이별 · 정답 레시피 인기도별 성능
  E5 유의성         부트스트랩 95% 신뢰구간 (혼합 − 인기순 등)
  E6 가중치 학습    (a) 정답 = 별점 4 이상   (b) 정답 = 실제로 고른 레시피 vs 안 고른 레시피
                    (c) 식이 제약 사용자만: 맛 만족도 계수가 커지는가   + 특징 하나씩 빼기
  E7 맛 만족도 타당성  레시피의 "딱 적당" 비율과 평균 별점의 상관 · JAR 값별 평균 별점
  E8 Word2Vec 설정  재료 벡터 차원 · 창 크기 바꿔 보기

입력  data/RAW_recipes.csv · data/RAW_interactions.csv · out/labeled_rule.csv(선택)
      out/recipe_vecs.npz 가 있으면(13번 결과) 벡터 학습을 건너뛴다 (같은 평가 분할)
출력  out/experiments.txt ★ (이 파일을 보내주면 됨) · out/exp_*.csv

실행
  python 16_experiments.py               전체 (10~20분)
  python 16_experiments.py --quick       평가 사용자 · 표본을 줄여 빠르게 (5분 안팎)
  python 16_experiments.py --only E2,E3  일부만
"""

import argparse
import importlib.util
import math
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

spec = importlib.util.spec_from_file_location("w2v13", os.path.join(HERE, "13_w2v_recommend.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
log, bar, zscore = M.log, M.bar, M.zscore

DEMAND = {   # 12_target_check.py 와 같은 정의
    "저염": r"\b(?:low[- ]?sodium|low[- ]?salt|salt[- ]?free|no[- ]salt diet|sodium[- ]restrict\w*|"
            r"blood pressure|hypertensi\w+|heart (?:healthy|diet|patient|condition)|"
            r"renal|dialysis|congestive heart|watch(?:ing)? (?:my |our |his |her )?(?:salt|sodium))\b",
    "저당": r"\b(?:diabetic|diabetes|blood sugar|sugar[- ]free|no sugar added|splenda|stevia|"
            r"sugar substitute|low[- ]sugar|insulin)\b",
    "다이어트": r"\b(?:weight watchers|ww points|points? plus|lose weight|losing weight|weight loss|"
               r"low[- ]?cal(?:orie)?|calorie count\w*|on a diet|dieting|low[- ]?fat|low[- ]?carb|keto)\b",
}
DIET_AXES = {"저염": ["salty"], "저당": ["sweet"], "다이어트": ["rich", "dryness"]}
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


def boot_ci(diff, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, float)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ── 베이스라인 모델 ───────────────────────────────────────────
class Baselines:
    """ItemKNN · PureSVD · TF-IDF 재료 — 모두 레시피 전체 점수 벡터를 낸다."""

    def __init__(self, R, train, k_svd=64):
        n_items = len(R.rec)
        pos = train[(train["rating"] >= M.POS_RATING) & train["recipe_id"].isin(R.idx.index)]
        uids = pos["user_id"].unique()
        self.uidx = pd.Series(np.arange(len(uids)), index=uids)
        r = self.uidx[pos["user_id"]].to_numpy()
        c = R.idx[pos["recipe_id"]].to_numpy()
        X = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(uids), n_items))
        X.data[:] = 1.0
        X.sum_duplicates()
        X.data[:] = 1.0
        self.X = X
        log(f"   사용자 × 레시피 행렬 {X.shape[0]:,} × {X.shape[1]:,} · 고평가 {X.nnz:,}건")
        # ItemKNN: 열(레시피)마다 길이 1로 → Xn^T Xn = 레시피 간 코사인
        cn = np.sqrt(np.asarray(X.sum(0)).ravel())
        cn[cn == 0] = 1
        self.Xn = (X @ sp.diags(1 / cn)).tocsc()
        self.XnT = self.Xn.T.tocsr()
        # PureSVD
        log(f"   PureSVD (k={k_svd}) 분해")
        _, s, Vt = svds(X.astype(np.float64), k=k_svd)
        self.Q = Vt.T.astype(np.float32)
        # TF-IDF 재료
        vocab = {}
        rows, cols = [], []
        for i, L in enumerate(R.rec["ing_list"]):
            for t in set(L):
                j = vocab.setdefault(t, len(vocab))
                rows.append(i)
                cols.append(j)
        T = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_items, len(vocab)))
        df = np.asarray((T > 0).sum(0)).ravel()
        idf = np.log(n_items / np.maximum(df, 1)).astype(np.float32)
        T = T @ sp.diags(idf)
        rn = np.sqrt(np.asarray(T.multiply(T).sum(1)).ravel())
        rn[rn == 0] = 1
        self.T = (sp.diags(1 / rn) @ T).tocsr()

    def itemknn(self, rows):
        a = np.asarray(self.Xn[:, rows].sum(1)).ravel()
        return np.asarray(self.XnT @ a).ravel()

    def puresvd(self, rows):
        return self.Q @ self.Q[rows].sum(0)

    def tfidf(self, rows, w):
        ww = np.where(w > 0, w, 0.0) if (w > 0).any() else np.ones_like(w)
        p = np.asarray(self.T[rows].multiply(ww[:, None]).sum(0)).ravel()
        return np.asarray(self.T @ p).ravel()


def profile_w(ratings, dates, kind):
    r = np.asarray(ratings, float)
    base = np.where(r > 0, r - 3, 1.0)
    if kind == "uniform":
        return np.ones_like(base)
    if kind == "recency":       # 최근 기록일수록 크게 (반감기 = 기록 10개)
        age = np.arange(len(r))[::-1]
        return base * 0.5 ** (age / 10)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-users", type=int, default=5000)
    ap.add_argument("--full-users", type=int, default=1000)
    ap.add_argument("--neg", type=int, default=99)
    ap.add_argument("--lr-samples", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--retrain", action="store_true", help="out/recipe_vecs.npz 가 있어도 벡터를 다시 학습")
    args = ap.parse_args()
    if args.quick:
        args.full_users, args.lr_samples = 300, 15000
    only = set(x.strip().upper() for x in args.only.split(",") if x.strip())
    run = lambda e: not only or e in only
    T0 = time.time()

    head("방법론 실험 모음 (16_experiments.py)")
    rec, rv = M.load(0)
    train, test = M.split_last_out(rv, args.eval_users, 5, args.seed)
    rec = M.recipe_stats(rec, train)

    if os.path.exists("out/recipe_vecs.npz") and not args.retrain:
        z = np.load("out/recipe_vecs.npz")
        if len(z["ids"]) == len(rec) and (z["ids"] == rec["id"].to_numpy()).all():
            ingr, item, has = z["ingr"], z["item"], z["has_item"]
            log("   out/recipe_vecs.npz 재사용 (13번과 같은 평가 분할)")
        else:
            args.retrain = True
    else:
        args.retrain = True
    if args.retrain:
        _, ingr = M.train_ingredient(rec, 100, 10, args.seed)
        _, item, has, _ = M.train_item(rec, train, 100, 10, args.seed)
    R = M.Recommender(rec, ingr, item, has, 0.5)
    say(f"레시피 {len(rec):,} · 리뷰 {len(rv):,} · 평가 사용자 {len(test):,}")

    # ── E1 라벨 품질 ──
    if run("E1"):
        head("E1 · 맛 축별 JAR 라벨 품질")
        rows_ = []
        for a, (ko, lo_w, hi_w) in M.TASTE_AXES.items():
            if a not in rv.columns:
                continue
            v = rv.dropna(subset=[a])
            per = v.groupby("recipe_id").size()
            vc = v[a].value_counts(normalize=True)
            rows_.append({"축": ko, "라벨": len(v), "라벨 있는 레시피": len(per),
                          "3건 이상 레시피": int((per >= 3).sum()),
                          "−2": vc.get(-2, 0), "−1": vc.get(-1, 0), "0": vc.get(0, 0), "+1": vc.get(1, 0), "+2": vc.get(2, 0)})
            say(f"  {ko:<5} 라벨 {len(v):>7,} · 레시피 {len(per):>6,}개 (3건 이상 {int((per >= 3).sum()):>5,}) · "
                f"−2 {vc.get(-2, 0) * 100:4.1f}% −1 {vc.get(-1, 0) * 100:4.1f}% 0 {vc.get(0, 0) * 100:4.1f}% "
                f"+1 {vc.get(1, 0) * 100:4.1f}% +2 {vc.get(2, 0) * 100:4.1f}%")
        if rows_:
            pd.DataFrame(rows_).to_csv("out/exp_E1_labels.csv", index=False, encoding="utf-8-sig")
            say("  해석: 리뷰는 불만이 있을 때 그 맛을 말하는 경향 → '과함' 쪽으로 쏠리고, '딱 적당'은 적게 잡힌다.")
            say("        레시피 대부분은 라벨이 0~2건이라 레시피 단위 맛 만족도는 전체 평균에 가깝게 보정된다.")

    # ── 공통: 평가 사용자 히스토리 ──
    hist = {u: g for u, g in train.groupby("user_id")}
    users = []
    for t in test.itertuples(index=False):
        g = hist.get(t.user_id)
        if g is None or t.recipe_id not in R.idx.index:
            continue
        g = g[g["recipe_id"].isin(R.idx.index)]
        if len(g) == 0:
            continue
        users.append((t.user_id, int(R.idx[t.recipe_id]), R.idx[g["recipe_id"]].to_numpy(),
                      g["rating"].to_numpy(), g["date"].to_numpy()))
    say(f"평가 가능한 사용자 {len(users):,}명")

    B = None
    if run("E2") or run("E3") or run("E4") or run("E5"):
        log("[베이스라인] ItemKNN · PureSVD · TF-IDF 준비")
        B = Baselines(R, train)

    pop = R.pop.astype(float)
    rating = R.rec["rating_bayes"].to_numpy()
    pool = np.flatnonzero(R.pop > 0)
    pw = pop[pool] / pop[pool].sum()

    def scorers(rows, ratings, dates):
        w = profile_w(ratings, dates, "rating")
        return {
            "인기순": lambda c: pop[c],
            "별점순": lambda c: rating[c],
            "ItemKNN": lambda c, s=B.itemknn(rows) if B else None: s[c],
            "PureSVD": lambda c, s=B.puresvd(rows) if B else None: s[c],
            "TF-IDF 재료": lambda c, s=B.tfidf(rows, w) if B else None: s[c],
            "W2V 재료": lambda c: R.cosine(rows, w, c, "ingr"),
            "W2V 행동": lambda c: R.cosine(rows, w, c, "item"),
            "W2V 혼합": lambda c: R.cosine(rows, w, c, "hybrid"),
        }

    # ── E2 표본 평가 ──
    per_user = {}
    if run("E2") or run("E5"):
        head("E2 · 추천 방법 비교 (정답 1 + 오답 99, Hit@10 · NDCG@10)")
        rng = np.random.default_rng(args.seed)
        res = {}
        extra_names = ["혼합 행동 0%", "혼합 행동 25%", "혼합 행동 75%", "혼합 행동 100%",
                       "취향 균등 가중", "취향 최근 가중"]
        for n_done, (u, tgt, rows, ratings, dates) in enumerate(users, 1):
            bar(n_done, len(users), "표본 평가", 1000)
            S = scorers(rows, ratings, dates)
            for mode in ("쉬운", "어려운"):
                neg = rng.choice(pool, args.neg + len(rows) + 20, replace=False, p=None if mode == "쉬운" else pw)
                neg = np.setdiff1d(neg, np.append(rows, tgt))
                cand = np.append(tgt, rng.permutation(neg)[:args.neg])
                sc = {k: f(cand) for k, f in S.items()}
                for wi, nm in zip((0.0, 0.25, 0.75, 1.0), extra_names[:4]):
                    R.w_item = wi
                    sc[nm] = R.cosine(rows, profile_w(ratings, dates, "rating"), cand, "hybrid")
                R.w_item = 0.5
                sc["취향 균등 가중"] = R.cosine(rows, profile_w(ratings, dates, "uniform"), cand, "hybrid")
                sc["취향 최근 가중"] = R.cosine(rows, profile_w(ratings, dates, "recency"), cand, "hybrid")
                sc["무작위"] = rng.random(len(cand))
                for k, s in sc.items():
                    s = np.asarray(s, float) + rng.random(len(s)) * 1e-9
                    rank = int((s > s[0]).sum())
                    res.setdefault((mode, k), []).append((rank < 10, ndcg1(rank, 10)))
                    per_user.setdefault((mode, k), []).append(rank < 10)
        names = ["무작위", "인기순", "별점순", "ItemKNN", "PureSVD", "TF-IDF 재료", "W2V 재료", "W2V 행동", "W2V 혼합"] + extra_names
        rows_ = []
        say(f"{'방법':<16}{'쉬운 Hit':>10}{'쉬운 NDCG':>11}{'어려운 Hit':>12}{'어려운 NDCG':>13}")
        for k in names:
            e, h = np.array(res[("쉬운", k)]), np.array(res[("어려운", k)])
            rows_.append({"방법": k, "쉬운_Hit10": e[:, 0].mean(), "쉬운_NDCG10": e[:, 1].mean(),
                          "어려운_Hit10": h[:, 0].mean(), "어려운_NDCG10": h[:, 1].mean()})
            if k == extra_names[0]:
                say("  ── 혼합 비율 · 취향 가중 방식 ──")
            say(f"{k:<16}{e[:, 0].mean():>10.3f}{e[:, 1].mean():>11.3f}{h[:, 0].mean():>12.3f}{h[:, 1].mean():>13.3f}")
        pd.DataFrame(rows_).to_csv("out/exp_E2_sampled.csv", index=False, encoding="utf-8-sig")
        say("  ItemKNN = 같은 사람이 좋아한 레시피끼리의 코사인 · PureSVD = 사용자×레시피 행렬 분해(k=64)")
        say("  TF-IDF 재료 = 재료 단어 빈도 벡터 (Word2Vec 재료와 비교용)")

    # ── E5 유의성 ──
    if run("E5") and per_user:
        head("E5 · 부트스트랩 95% 신뢰구간 (어려운 시험 Hit@10 차이, 사용자 단위)")
        base = np.array(per_user[("어려운", "W2V 혼합")], float)
        for other in ("인기순", "ItemKNN", "PureSVD", "TF-IDF 재료", "W2V 재료", "W2V 행동"):
            d = base - np.array(per_user[("어려운", other)], float)
            m, lo, hi = boot_ci(d)
            sig = "유의" if lo > 0 or hi < 0 else "차이 없음"
            say(f"  W2V 혼합 − {other:<10} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {sig}")

    # ── E3 전체 순위 · E4 구간 ──
    full = []
    if run("E3") or run("E4"):
        head(f"E3 · 전체 순위 평가 (사용자 {min(args.full_users, len(users)):,}명 · 레시피 {len(rec):,}개 전체에서 순위)")
        rng = np.random.default_rng(args.seed + 1)
        sel = [users[i] for i in rng.permutation(len(users))[:args.full_users]]
        allc = np.arange(len(rec))
        logpop = np.log1p(pop)
        names = ["인기순", "ItemKNN", "PureSVD", "TF-IDF 재료", "W2V 재료", "W2V 행동", "W2V 혼합"]
        tops = {k: [] for k in names}
        for n_done, (u, tgt, rows, ratings, dates) in enumerate(sel, 1):
            bar(n_done, len(sel), "전체 순위", 200)
            S = scorers(rows, ratings, dates)
            for k in names:
                s = np.asarray(S[k](allc), float).copy()
                s[rows] = -np.inf
                rank = int((s > s[tgt]).sum())
                top = np.argpartition(-s, 10)[:10]
                tops[k].append(top)
                full.append({"user": u, "방법": k, "rank": rank, "hist": len(rows), "tgt_pop": pop[tgt]})
        F = pd.DataFrame(full)
        rows_ = []
        say(f"{'방법':<14}{'Hit@10':>8}{'Hit@50':>8}{'NDCG@10':>9}{'MRR':>8}{'중앙 순위':>10}{'커버리지':>9}{'추천 평균 인기':>13}")
        for k in names:
            f = F[F["방법"] == k]
            hit10, hit50 = (f["rank"] < 10).mean(), (f["rank"] < 50).mean()
            nd = np.mean([ndcg1(r, 10) for r in f["rank"]])
            mrr = np.mean(1 / (f["rank"] + 1))
            cov = len(np.unique(np.concatenate(tops[k]))) / len(rec)
            ap_ = np.mean([logpop[t].mean() for t in tops[k]])
            rows_.append({"방법": k, "Hit10": hit10, "Hit50": hit50, "NDCG10": nd, "MRR": mrr,
                          "중앙순위": f["rank"].median(), "커버리지": cov, "추천평균logpop": ap_})
            say(f"{k:<14}{hit10:>8.3f}{hit50:>8.3f}{nd:>9.3f}{mrr:>8.4f}{f['rank'].median():>10,.0f}{cov * 100:>8.2f}%{ap_:>13.2f}")
        say(f"  (전체 레시피 평균 logpop {logpop.mean():.2f} · 커버리지 = 모든 사용자 추천 10개에 한 번이라도 나온 레시피 비율)")
        pd.DataFrame(rows_).to_csv("out/exp_E3_full.csv", index=False, encoding="utf-8-sig")

        if run("E4"):
            head("E4 · 구간 분석 (전체 순위 Hit@50)")
            F["기록"] = pd.cut(F["hist"], [0, 9, 19, 49, 10 ** 9], labels=["5~9", "10~19", "20~49", "50+"])
            q = F.drop_duplicates("user")["tgt_pop"].quantile([1 / 3, 2 / 3]).to_numpy()
            F["정답 인기"] = pd.cut(F["tgt_pop"], [-1, q[0], q[1], 10 ** 9], labels=["낮음", "중간", "높음"])
            for col in ("기록", "정답 인기"):
                tab = F.assign(h=F["rank"] < 50).pivot_table(index=col, columns="방법", values="h", aggfunc="mean")
                cnt = F.drop_duplicates("user")[col].value_counts()
                say(f"\n  {col}별 (사용자 수)")
                say("  " + f"{'':<8}" + "".join(f"{k:>12}" for k in names))
                for idx in tab.index:
                    say(f"  {str(idx) + ' (' + str(cnt.get(idx, 0)) + ')':<8}" + "".join(f"{tab.loc[idx, k]:>12.3f}" for k in names))
                tab.to_csv(f"out/exp_E4_{'hist' if col == '기록' else 'pop'}.csv", encoding="utf-8-sig")

    # ── E6 가중치 학습 ──
    if run("E6"):
        head("E6 · 점수 비중을 데이터로 학습 (로지스틱 회귀)")
        log("[E6] 시간 분할 · 앞 시기로 행동 벡터 재학습")
        d = rv.dropna(subset=["date"])
        cut = d["date"].quantile(0.8)
        early, late = d[d["date"] <= cut], d[d["date"] > cut]
        late = late[~late["user_id"].isin(set(test["user_id"]))]
        rec_e = M.recipe_stats(rec.copy(), early)
        _, item_e, has_e, _ = M.train_item(rec_e, early, 100, 5, args.seed)
        Re = M.Recommender(rec_e, ingr, item_e, has_e, 0.5)
        hist_e = early.groupby("user_id")[["recipe_id", "rating"]].apply(lambda g: list(zip(g.recipe_id, g.rating)))
        late = late[late["user_id"].isin(hist_e.index) & late["recipe_id"].isin(Re.idx.index)]

        # 식이 제약 사용자: 리뷰 어디에서든 그 식단을 언급한 사람
        log("[E6] 식이 제약 언급 사용자 찾기")
        txt = pd.read_csv("data/RAW_interactions.csv", usecols=["user_id", "review"])
        txt["review"] = txt["review"].fillna("").astype(str).str.lower()
        diet_users = {k: set(txt.loc[txt["review"].str.contains(rx, regex=True), "user_id"]) for k, rx in DEMAND.items()}
        del txt
        for k, s in diet_users.items():
            say(f"  {k} 언급 사용자 {len(s):,}명")

        rng = np.random.default_rng(args.seed)
        pool_e = np.flatnonzero(Re.pop > 0)
        pw_e = Re.pop[pool_e] / Re.pop[pool_e].sum()
        taste_all = Re.taste(None)
        taste_by = {k: Re.taste(ax) for k, ax in DIET_AXES.items()}

        def build(sample, neg_mode):
            """neg_mode=None: 정답=별점 4 이상 / 'pop': 고른 레시피(1) vs 인기 비례로 뽑은 안 고른 레시피(0)."""
            X, y, uu, dk = [], [], [], []
            for n_done, t in enumerate(sample.itertuples(index=False), 1):
                bar(n_done, len(sample), "특징 계산", 10000)
                rows, w = Re.rows(hist_e[t.user_id])
                if len(rows) == 0:
                    continue
                tgt = int(Re.idx[t.recipe_id])
                dkey = next((k for k in DIET_AXES if t.user_id in diet_users[k]), None)
                tv = taste_by[dkey] if dkey else taste_all
                if neg_mode is None:
                    if t.rating <= 0:
                        continue
                    X.append(Re.features(rows, w, np.array([tgt]), tv)[0])
                    y.append(int(t.rating >= M.POS_RATING))
                    uu.append(t.user_id)
                    dk.append(dkey)
                else:
                    neg = rng.choice(pool_e, 5, p=pw_e)
                    neg = [n for n in neg if n != tgt and n not in set(rows)][:1]
                    if not neg:
                        continue
                    F2 = Re.features(rows, w, np.array([tgt, neg[0]]), tv)
                    X += [F2[0], F2[1]]
                    y += [1, 0]
                    uu += [t.user_id, t.user_id]
                    dk += [dkey, dkey]
            return np.array(X), np.array(y), np.array(uu), np.array(dk, dtype=object)

        def fit_eval(X, y, uu, label, cols=None):
            cols = list(range(X.shape[1])) if cols is None else cols
            X = X[:, cols]
            us = np.unique(uu)
            te_u = set(rng.choice(us, max(1, len(us) // 5), replace=False))
            te = np.array([u in te_u for u in uu])
            mu, sd = X[~te].mean(0), X[~te].std(0)
            sd[sd == 0] = 1
            b = M.fit_logistic((X[~te] - mu) / sd, y[~te])
            a = M.auc(((X[te] - mu) / sd) @ b[1:], y[te]) if te.any() and 0 < y[te].mean() < 1 else float("nan")
            mu2, sd2 = X.mean(0), X.std(0)
            sd2[sd2 == 0] = 1
            b2 = M.fit_logistic((X - mu2) / sd2, y)
            return a, b2, mu2, sd2

        def report(X, y, uu, title):
            a, b, mu, sd = fit_eval(X, y, uu, title)
            say(f"\n  [{title}] 표본 {len(y):,} · 정답 1 비율 {y.mean() * 100:.0f}% · AUC {a:.3f}")
            say("    계수 " + " · ".join(f"{f} {c:+.3f}" for f, c in zip(M.FEATURES, b[1:])))
            abl = []
            for j, f in enumerate(M.FEATURES):
                cols = [i for i in range(len(M.FEATURES)) if i != j]
                a2, *_ = fit_eval(X, y, uu, title, cols)
                abl.append(f"{f} {a2 - a:+.3f}")
            say("    하나씩 뺐을 때 AUC 변화 " + " · ".join(abl))
            return a, b, mu, sd

        sample = late.sample(min(args.lr_samples, len(late)), random_state=args.seed)
        log("[E6-a] 정답 = 별점 4 이상")
        Xa, ya, ua, _ = build(sample, None)
        report(Xa, ya, ua, "a · 정답 = 별점 4 이상 (이미 고른 레시피 중 만족했나)")
        log("[E6-b] 정답 = 고른 레시피 vs 안 고른 레시피")
        Xb, yb, ub, db = build(sample, "pop")
        ab, bb, mub, sdb = report(Xb, yb, ub, "b · 정답 = 실제로 고른 레시피 vs 인기 비례로 뽑은 안 고른 레시피")

        # (c) 식이 제약 사용자만 (고른 사용자 표본을 따로 넉넉히)
        diet_all = set().union(*diet_users.values())
        late_d = late[late["user_id"].isin(diet_all)]
        sample_d = late_d.sample(min(args.lr_samples, len(late_d)), random_state=args.seed + 1)
        log(f"[E6-c] 식이 제약 사용자 표본 {len(sample_d):,}")
        Xc, yc, uc, dc = build(sample_d, "pop")
        say(f"\n  [c · 식이 제약 언급 사용자만, 맛 만족도는 그 사람 제약의 맛 축으로]")
        for k in [None] + list(DIET_AXES):
            m = np.ones(len(yc), bool) if k is None else (dc == k)
            if m.sum() < 400:
                say(f"    {k or '전체'}: 표본 부족 ({int(m.sum())})")
                continue
            a, b, *_ = fit_eval(Xc[m], yc[m], uc[m], "c")
            bs = []
            idx = np.flatnonzero(m)
            us = np.unique(uc[m])
            for _ in range(100):
                pick = set(rng.choice(us, len(us), replace=True))
                ii = idx[np.isin(uc[idx], list(pick))]
                if len(ii) < 200:
                    continue
                X_ = Xc[ii]
                mu_, sd_ = X_.mean(0), X_.std(0)
                sd_[sd_ == 0] = 1
                bs.append(M.fit_logistic((X_ - mu_) / sd_, yc[ii])[4])
            lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (np.nan, np.nan)
            say(f"    {k or '전체':<5} 표본 {int(m.sum()):>6,} · AUC {a:.3f} · 맛 만족도 계수 {b[4]:+.3f} [95% {lo:+.3f}, {hi:+.3f}]"
                f" · 재료 {b[1]:+.3f} · 행동 {b[2]:+.3f} · 별점 {b[5]:+.3f}")

        # (b) 가중치를 어려운 시험에 넣어 보기
        lw = {"mean": mub, "std": sdb, "coef": bb[1:]}
        R.lw = lw
        rng2 = np.random.default_rng(args.seed + 7)
        hit_l, hit_h = [], []
        tv = R.taste(None)
        for u, tgt, rows, ratings, dates in users:
            w = profile_w(ratings, dates, "rating")
            neg = rng2.choice(pool, args.neg + len(rows) + 20, replace=False, p=pw)
            neg = np.setdiff1d(neg, np.append(rows, tgt))
            cand = np.append(tgt, rng2.permutation(neg)[:args.neg])
            for s, lst in ((R.learned_score(rows, w, cand, tv), hit_l), (R.cosine(rows, w, cand, "hybrid"), hit_h)):
                s = s + rng2.random(len(s)) * 1e-9
                lst.append(int((s > s[0]).sum()) < 10)
        R.lw = None
        say(f"\n  어려운 시험 Hit@10: (b) 학습 가중치 {np.mean(hit_l):.3f} · W2V 혼합 {np.mean(hit_h):.3f}")
        say("  해석: (a)는 '이미 고른 것 중 만족' 을, (b)는 '무엇을 고를지' 를 맞힌다. 추천 순위에는 (b)가 맞는 목표.")

    # ── E7 맛 만족도 타당성 ──
    if run("E7"):
        head("E7 · 맛 만족도가 별점과 관련 있나")
        rated = rv[rv["rating"] > 0]
        for a, (ko, lo_w, hi_w) in M.TASTE_AXES.items():
            if a not in rv.columns:
                continue
            v = rated.dropna(subset=[a])
            g = v.groupby(a)["rating"].agg(["mean", "size"])
            say(f"  {ko:<5} JAR 값별 평균 별점  " + " · ".join(f"{int(i):+d}: {r['mean']:.2f}({int(r['size']):,})" for i, r in g.iterrows()))
            per = v.groupby("recipe_id").agg(n=(a, "size"), jr=(a, lambda s: (s == 0).mean()))
            per = per[per["n"] >= 3]
            mr = rated.groupby("recipe_id")["rating"].mean().reindex(per.index)
            if len(per) >= 30:
                rho = per["jr"].rank().corr(mr.rank())
                say(f"        레시피 단위 (라벨 3건 이상 {len(per):,}개): '딱 적당' 비율 vs 평균 별점 스피어만 ρ = {rho:+.3f}")

    # ── E8 Word2Vec 설정 ──
    if run("E8"):
        head("E8 · 재료 Word2Vec 설정 바꿔 보기 (어려운 시험 Hit@10, 재료 벡터만)")
        sub = users[:min(2000, len(users))]
        rng = np.random.default_rng(args.seed + 3)
        negs = []
        for u, tgt, rows, ratings, dates in sub:
            neg = rng.choice(pool, args.neg + len(rows) + 20, replace=False, p=pw)
            neg = np.setdiff1d(neg, np.append(rows, tgt))
            negs.append(np.append(tgt, rng.permutation(neg)[:args.neg]))
        from gensim.models import Word2Vec
        dfc = pd.Series([t for L in rec["ing_list"] for t in set(L)]).value_counts()
        idf = np.log(len(rec) / dfc)
        sents = [L for L in rec["ing_list"] if len(L) >= 2]
        for dim, win, sg in ((50, 40, 1), (100, 40, 1), (200, 40, 1), (100, 5, 1), (100, 40, 0)):
            log(f"[E8] dim={dim} window={win} {'skip-gram' if sg else 'CBOW'}")
            w2v = Word2Vec(sents, vector_size=dim, window=win, min_count=5, sg=sg, negative=10,
                           sample=1e-3, epochs=5, workers=os.cpu_count() or 4, seed=args.seed)
            Mx = np.zeros((len(rec), dim), np.float32)
            for i, L in enumerate(rec["ing_list"]):
                vs = [(w2v.wv[t], idf.get(t, 1.0)) for t in L if t in w2v.wv]
                if vs:
                    Mx[i] = np.average([v for v, _ in vs], axis=0, weights=[x for _, x in vs])
            Mx = M.normalize(Mx)
            hits = []
            for (u, tgt, rows, ratings, dates), cand in zip(sub, negs):
                w = profile_w(ratings, dates, "rating")
                ww = w if (w > 0).any() else np.ones_like(w)
                p = (Mx[rows] * ww[:, None]).sum(0)
                s = Mx[cand] @ p + rng.random(len(cand)) * 1e-9
                hits.append(int((s > s[0]).sum()) < 10)
            say(f"  차원 {dim:>3} · 창 {win:>2} · {'skip-gram' if sg else 'CBOW     '}  Hit@10 {np.mean(hits):.3f}  (사용자 {len(sub):,}명 · epoch 5)")

    say(f"\n소요 {(time.time() - T0) / 60:.1f}분")
    with open("out/experiments.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("\n→ out/experiments.txt")


if __name__ == "__main__":
    main()
