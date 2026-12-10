"""
7단계: 사람이 직접 채점한 정답으로 모든 방법을 평가한다.

척도는 소비자 관능검사 표준인 JAR(Just-About-Right) 5점이다.
  −2 너무 부족 · −1 약간 부족 · 0 딱 좋음 · +1 약간 과함 · +2 너무 과함
두 사람이 따로 채점해서 일치도(가중 카파)가 높으면, 이 기준으로 사람들이
같은 판단을 내릴 수 있다는 근거가 된다.

모드 1 · make   채점 시트 만들기
  out/gold_A.csv, out/gold_B.csv 를 만든다. 두 분이 각자 하나씩 채점.
  out/gold_guide.txt 에 JAR 채점 기준표가 같이 나온다. 채점 전에 둘이 같이 읽을 것.

모드 2 · score  채점 끝난 시트로 평가
  · 두 사람 일치도 (카파)
  · 규칙 / 교사 LLM(zero-shot · few-shot) / 학습 모델의 정확도·커버리지
      out/teacher_gold*.csv 가 있으면 전부 비교한다 (예: teacher_gold_fs10.csv → few-shot 10)
      few-shot 예시로 쓴 리뷰(out/fewshot_ids.json)는 모든 방법의 평가에서 뺀다
  · 재료 추출: 사전 방식 vs NER 모델

실행
  python 07_gold.py make --n 300
  python 07_gold.py score
출력
  out/compare.txt, out/compare.csv  ★ 발표용
"""

import argparse
import glob
import json
import os
import random

import numpy as np
import pandas as pd

import config as C

AX_COLS = [C.ko(k) for k in C.KEYS]


def make(n, seed=42):
    df = pd.read_csv("out/reviews.csv")
    if "review_id" not in df.columns:
        df["review_id"] = df.index
    rng = random.Random(seed)
    text = df["review"].astype(str)
    per = max(1, n // (len(C.KEYS) + 1))
    picked, seen = [], set()
    for rx in [C.MENTION[k] for k in C.KEYS] + [C.SUB_TRIGGER]:
        ids = df.index[text.str.contains(rx)].tolist()
        rng.shuffle(ids)
        new = [i for i in ids if i not in seen][:per]
        picked += new; seen.update(new)
    picked = picked[:n]

    sheet = df.loc[picked, ["review_id", "review"]].copy()
    for c in AX_COLS:
        sheet[c] = ""
    sheet["재료"] = ""
    sheet = sheet.sample(frac=1, random_state=seed)   # 축 순서가 드러나지 않게 섞기
    for who in ("A", "B"):
        sheet.to_csv(f"out/gold_{who}.csv", index=False, encoding="utf-8-sig")
    with open("out/gold_guide.txt", "w", encoding="utf-8") as f:
        f.write(C.jar_guide_ko() + "\n")
    print(f"→ out/gold_A.csv, out/gold_B.csv  ({len(sheet)}건), out/gold_guide.txt (JAR 채점 기준)")
    print("  두 분이 각자 채점. 서로 보지 말 것. 엑셀로 열어서 칸을 채우고 CSV(UTF-8)로 저장")


def read_sheet(path):
    s = pd.read_csv(path, encoding="utf-8-sig")
    for c in AX_COLS:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    s["재료"] = s["재료"].fillna("").astype(str)
    return s.set_index("review_id")


def weighted_kappa(a, b, labels=(-2, -1, 0, 1, 2)):
    """이차 가중 카파. 순서가 있는 척도에서 1점 차이보다 4점 차이를 더 크게 본다."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 5:
        return float("nan")
    k = len(labels); idx = {l: i for i, l in enumerate(labels)}
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[idx[int(x)], idx[int(y)]] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den else float("nan")


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 5:
        return float("nan")
    po = (a == b).mean()
    pe = sum((a == v).mean() * (b == v).mean() for v in set(a) | set(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def eval_axis(gold, pred):
    g_m, p_m = gold.notna(), pred.notna()
    both = g_m & p_m
    return {
        "정답 언급": int(g_m.sum()),
        "커버리지": round(float(both.sum() / g_m.sum()), 3) if g_m.sum() else float("nan"),
        "헛점수": round(float(((~g_m) & p_m).sum() / max((~g_m).sum(), 1)), 3),
        "정확": round(float((gold[both] == pred[both]).mean()), 3) if both.sum() else float("nan"),
        "±1 이내": round(float(((gold[both] - pred[both]).abs() <= 1).mean()), 3) if both.sum() else float("nan"),
        "가중카파": round(weighted_kappa(gold[both], pred[both]), 3),
        # JAR 중심(0, 딱 좋음)을 얼마나 주는가. 사람과 크게 다르면 척도 쏠림
        "딱좋음% 사람": round(float((gold[g_m] == 0).mean()), 3) if g_m.sum() else float("nan"),
        "딱좋음% 방법": round(float((pred[p_m] == 0).mean()), 3) if p_m.sum() else float("nan"),
    }


def ing_set(s):
    return {x.strip().lower() for x in str(s).split(";") if x.strip()}


def ing_prf(gold_sets, pred_sets):
    tp = sum(len(g & p) for g, p in zip(gold_sets, pred_sets))
    fp = sum(len(p - g) for g, p in zip(gold_sets, pred_sets))
    fn = sum(len(g - p) for g, p in zip(gold_sets, pred_sets))
    pr = tp / (tp + fp) if tp + fp else float("nan")
    rc = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * pr * rc / (pr + rc) if (pr == pr and rc == rc and pr + rc) else float("nan")
    return round(pr, 3), round(rc, 3), round(f1, 3)


def score():
    A = read_sheet("out/gold_A.csv")
    has_B = os.path.exists("out/gold_B.csv")
    lines, rows = [], []

    if has_B:
        B = read_sheet("out/gold_B.csv")
        common = A.index.intersection(B.index)          # B 가 일부만 채점해도 된다 (예: 300 중 100)
        Ac, B = A.loc[common], B.loc[common]
        lines.append("── 두 사람 채점 일치도 ─────────────────────────────")
        lines.append(f"  두 사람이 모두 채점한 리뷰 {len(common)}건으로 계산 (A 전체 {len(A)}건)")
        lines.append(f"{'축':<8}{'언급 일치 κ':>12}{'점수 일치 가중κ':>16}{'둘 다 언급':>11}")
        for c in AX_COLS:
            both = Ac[c].notna() & B[c].notna()
            lines.append(f"{c:<8}{cohen_kappa(Ac[c].notna().astype(int), B[c].notna().astype(int)):>12.3f}"
                         f"{weighted_kappa(Ac.loc[both, c], B.loc[both, c]):>16.3f}{int(both.sum()):>11}")
        lines.append("  0.6 이상이면 상당한 일치, 0.8 이상이면 거의 완전한 일치로 본다")
        # 정답: 둘 다 채점한 리뷰는 합치고, 나머지는 A 의 채점을 그대로 쓴다
        G = A.copy()
        for c in AX_COLS:
            a, b = Ac[c], B[c]
            G.loc[common, c] = np.where(a.notna() & b.notna(), np.round((a + b) / 2), a.fillna(b))
        G.loc[common, "재료"] = [";".join(sorted(ing_set(x) | ing_set(y))) for x, y in zip(Ac["재료"], B["재료"])]
        lines.append("")
    else:
        G = A
        lines.append("(gold_B.csv 가 없어 A 한 사람의 채점을 정답으로 씁니다)\n")

    if os.path.exists("out/fewshot_ids.json"):
        fs = set(json.load(open("out/fewshot_ids.json"))["ids"])
        drop = [i for i in G.index if i in fs]
        G = G.drop(index=drop)
        lines.append(f"few-shot 예시로 쓴 리뷰 {len(drop)}건은 평가에서 제외 → 평가 {len(G)}건\n")

    text = G["review"].astype(str)
    methods = {"규칙": {c: pd.Series([C.score_review(t, k) for t in text], index=G.index, dtype="float")
                        for k, c in zip(C.KEYS, AX_COLS)}}
    def tname(p):
        tag = os.path.basename(p)[len("teacher_gold"):-len(".csv")].strip("_")
        return "LLM zero-shot" if not tag else f"LLM few-shot {tag[2:]}" if tag.startswith("fs") else f"LLM {tag}"
    sources = [(tname(p), p) for p in sorted(glob.glob("out/teacher_gold*.csv"))] + [("학습 모델", "out/labeled_model.csv")]
    for name, path in sources:
        if os.path.exists(path):
            m = pd.read_csv(path).drop_duplicates("review_id").set_index("review_id").reindex(G.index)
            methods[name] = {c: pd.to_numeric(m[k], errors="coerce") for k, c in zip(C.KEYS, AX_COLS)}

    lines.append("── 방법별 성능 (사람 채점 기준) ────────────────────")
    lines.append("  커버리지 : 사람이 점수를 준 리뷰 중 방법도 점수를 준 비율")
    lines.append("  헛점수   : 사람은 언급 없다고 본 리뷰에 방법이 점수를 준 비율")
    lines.append("  정확     : 둘 다 점수를 준 리뷰에서 점수가 똑같은 비율")
    for name, pred in methods.items():
        lines.append(f"\n[{name}]")
        lines.append(f"{'축':<8}{'정답 언급':>9}{'커버리지':>9}{'헛점수':>8}{'정확':>7}{'±1 이내':>9}{'가중κ':>8}{'딱좋음% 사람/방법':>18}")
        for c in AX_COLS:
            r = eval_axis(G[c], pred[c])
            rows.append({"방법": name, "축": c, **r})
            lines.append(f"{c:<8}{r['정답 언급']:>9}{r['커버리지']:>9}{r['헛점수']:>8}"
                         f"{r['정확']:>7}{r['±1 이내']:>9}{r['가중카파']:>8}"
                         f"{r['딱좋음% 사람']:>11} / {r['딱좋음% 방법']}")

    if (G["재료"] != "").any():
        gold_sets = [ing_set(x) for x in G["재료"]]
        lines.append("\n── 재료 추출 (정밀도, 재현율, F1) ──────────────────")
        dict_sets = [{m.group(1).lower() for m in C.SUB_ITEM_RE.finditer(t)} for t in text]
        r = ing_prf(gold_sets, dict_sets)
        lines.append(f"  사전 방식   {r}")
        rows.append({"방법": "사전", "축": "재료", "정밀도": r[0], "재현율": r[1], "F1": r[2]})
        if os.path.exists("out/labeled_model.csv"):
            m = pd.read_csv("out/labeled_model.csv").drop_duplicates("review_id").set_index("review_id").reindex(G.index)
            if "ingredients" in m.columns:
                ner_sets = [{x.lower() for x in json.loads(v)} if isinstance(v, str) else set() for v in m["ingredients"]]
                r = ing_prf(gold_sets, ner_sets)
                lines.append(f"  NER 모델    {r}")
                rows.append({"방법": "NER", "축": "재료", "정밀도": r[0], "재현율": r[1], "F1": r[2]})

    txt = "\n".join(lines)
    print(txt)
    with open("out/compare.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    pd.DataFrame(rows).to_csv("out/compare.csv", index=False, encoding="utf-8-sig")
    print("\n→ out/compare.txt, out/compare.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "score"])
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    make(a.n) if a.mode == "make" else score()
