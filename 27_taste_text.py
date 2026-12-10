"""
27단계 (B안): 리뷰 텍스트를 입력으로 — '줄인 표현'까지의 앞부분 글을 TF-IDF 로

입력 X (텍스트)
  · 리뷰에서 실제로 줄인 표현이 끝나는 곳까지의 글 (예: "my husband is on a low sodium diet so i used half the salt")
  · 그 뒤 문장(= 정답을 읽는 곳)은 잘라 버림 → 정답 누설 없음
  · 앞부분에 "too salty, so I cut the salt" 처럼 맛 단어가 있으면 '원래 짰다'는 이유라서,
    맛 단어를 지운 버전도 따로 돌려 차이를 확인
모델
  ① 텍스트만        TF-IDF(단어 1 ~ 2개 묶음) → 로지스틱 회귀
  ② 텍스트(맛 단어 지움)
  ③ 랜덤 포레스트(64개 특징)만                       (25단계와 같은 것, 비교용)
  ④ ① + ③ 확률 평균
  ⑤ ② + ③ 확률 평균
평가: 25단계와 같은 레시피 단위 70 / 10 / 20 (test 5번), 규제 C · 임계값은 validation 에서 고름

입력  out/tc_data_*.npz (14단계), out/labeled_rule.csv
출력  out/taste_text.txt  ★ 요약
      out/taste_text_words.csv  결과 쪽으로 미는 단어 (전체 데이터로 학습한 로지스틱 계수)
실행  python 27_taste_text.py
"""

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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
_s = _u.spec_from_file_location("tc", "14_taste_change.py"); tc = _u.module_from_spec(_s); _s.loader.exec_module(tc)
T0 = time.time()
CLASSES = np.array([-1, 0, 1])
C_GRID = [0.1, 0.3, 1, 3]
W_GRID = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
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
    Q = np.zeros((len(P), 3)); Q[:, np.searchsorted(CLASSES, cls)] = P
    return Q


def text_proba(tr_txt, ytr, te_txt, C):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)
    A = vec.fit_transform(tr_txt)
    m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    m.fit(A, ytr)
    return full3(m.predict_proba(vec.transform(te_txt)), m.classes_)


def rf_proba(Xtr, ytr, Xte):
    m = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=0)
    m.fit(Xtr, ytr, sample_weight=cw(ytr))
    return full3(m.predict_proba(Xte), m.classes_)


def pick_w(P, y):
    best, bw = -1, (1, 1)
    for wl, wh in itertools.product(W_GRID, W_GRID):
        s = mf1(y, CLASSES[(P * np.array([wl, 1, wh])).argmax(1)])
        if s > best + 1e-9:
            best, bw = s, (wl, wh)
    return np.array([bw[0], 1, bw[1]])


def boot(y, p, n=500):
    rng = np.random.default_rng(0)
    s = [mf1(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(s, [2.5, 97.5])


def main():
    lab = pd.read_csv("out/labeled_rule.csv", usecols=["review"])
    out = []

    def say(s=""):
        print(s, flush=True); out.append(str(s))

    say("═" * 90)
    say("B안: 리뷰 텍스트(줄인 표현까지의 앞부분)를 입력으로 · 레시피 단위 70 / 10 / 20, test 5번")
    say("═" * 90)
    word_rows = []
    for mod in ["salt_down", "sugar_down", "fat_down"]:
        f = f"out/tc_data_{mod}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        if "rev_idx" not in z.files:
            raise SystemExit("npz 에 rev_idx 가 없습니다. 최신 14_taste_change.py 를 다시 돌리세요.")
        rx, axis = tc.MODS[mod][0], tc.MODS[mod][1]
        ko, lo_w, hi_w = [str(s) for s in z["info"]]
        y = z["y"].astype(int); g = z["groups"]
        X = np.hstack([np.nan_to_num(z["X"].astype(float)), z["MX"].astype(float)]
                      + ([z["UX"].astype(float)] if "UX" in z.files else []))
        pre, pre_nt = [], []
        for ri in z["rev_idx"]:
            t = str(lab.at[int(ri), "review"]).lower()
            m = tc.first_real(t, rx)
            p_ = t[:m.end()] if m else ""
            pre.append(p_)
            pre_nt.append(re.sub(rf"\b(?:{TASTE[axis]}|{TASTE_COMMON})\b", " ", p_))
        pre, pre_nt = np.array(pre, dtype=object), np.array(pre_nt, dtype=object)
        say(f"\n── {ko} · n = {len(y):,} · 앞부분 글 길이 중앙값 {int(np.median([len(s.split()) for s in pre]))}단어 ──")

        P = {k: np.zeros((len(y), 3)) for k in ["text", "text_nt", "rf", "mix", "mix_nt"]}
        pred = {k: np.zeros(len(y), int) for k in P}
        for fo, (dev, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g)):
            log(f"{ko}: 회차 {fo + 1}/5")
            tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=1 / 8, random_state=fo).split(X[dev], y[dev], g[dev]))
            tr, va = dev[tr_i], dev[va_i]
            Pv, Pt = {}, {}
            for k, T in [("text", pre), ("text_nt", pre_nt)]:
                best = max(C_GRID, key=lambda C: mf1(y[va], CLASSES[text_proba(T[tr], y[tr], T[va], C).argmax(1)]))
                Pv[k] = text_proba(T[tr], y[tr], T[va], best)
                Pt[k] = text_proba(T[dev], y[dev], T[te], best)
            Pv["rf"], Pt["rf"] = rf_proba(X[tr], y[tr], X[va]), rf_proba(X[dev], y[dev], X[te])
            Pv["mix"], Pt["mix"] = (Pv["text"] + Pv["rf"]) / 2, (Pt["text"] + Pt["rf"]) / 2
            Pv["mix_nt"], Pt["mix_nt"] = (Pv["text_nt"] + Pv["rf"]) / 2, (Pt["text_nt"] + Pt["rf"]) / 2
            for k in P:
                w = pick_w(Pv[k], y[va])
                P[k][te] = Pt[k]; pred[k][te] = CLASSES[(Pt[k] * w).argmax(1)]

        names = {"rf": f"③ 랜덤 포레스트 {X.shape[1]}개 특징 (25단계와 같음)", "text": "① 텍스트만",
                 "text_nt": "② 텍스트만 (맛 단어 지움)", "mix": "④ ① + ③ 섞기", "mix_nt": "⑤ ② + ③ 섞기"}
        say(f"  {'모델':<36}{'정확도':>7}{'macro-F1 [95% CI]':>24}{lo_w[:5]:>8}{'적당':>6}{hi_w[:6]:>8}{'AUC과함':>9}")
        for k in ["rf", "text", "text_nt", "mix", "mix_nt"]:
            f_ = f1_score(y, pred[k], labels=CLASSES, average=None, zero_division=0); ci = boot(y, pred[k])
            auc = roc_auc_score((y == 1).astype(int), P[k][:, 2]) if 0 < (y == 1).mean() < 1 else np.nan
            say(f"  {names[k]:<36}{(pred[k] == y).mean():>7.3f}{mf1(y, pred[k]):>11.3f} [{ci[0]:.2f}–{ci[1]:.2f}]"
                f"{f_[0]:>8.2f}{f_[1]:>6.2f}{f_[2]:>8.2f}{auc:>9.3f}")

        # 해석용: 전체로 학습한 텍스트 모델(맛 단어 지운 버전)의 단어 계수
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)
        A = vec.fit_transform(pre_nt)
        m = LogisticRegression(C=1, max_iter=2000, class_weight="balanced").fit(A, y)
        vocab = np.array(vec.get_feature_names_out())
        coefs = {m.classes_[1]: m.coef_[0]} if len(m.classes_) == 2 else dict(zip(m.classes_, m.coef_))
        for c, cf in coefs.items():
            if c == 0:
                continue
            top = np.argsort(-cf)[:12]
            nm = lo_w if c == -1 else hi_w
            say(f"  '{nm}' 쪽으로 미는 앞부분 단어: " + ", ".join(vocab[top]))
            for j in np.argsort(-cf)[:30]:
                word_rows.append({"바꾼 것": ko, "결과": nm, "단어": vocab[j], "계수": round(float(cf[j]), 3)})

    pd.DataFrame(word_rows).to_csv("out/taste_text_words.csv", index=False, encoding="utf-8-sig")
    open("out/taste_text.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    log("완료 → out/taste_text.txt")


if __name__ == "__main__":
    main()