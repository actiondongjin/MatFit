"""
1단계: 리뷰를 모으고, 레시피 메타데이터를 검증용으로 뽑아둔다.

이전 버전과 달리 '매운 레시피'로 미리 좁히지 않는다.
단맛·식감·난이도는 모든 레시피에서 나오기 때문이다.

입력 (Kaggle → data/)
  data/RAW_recipes.csv
  data/RAW_interactions.csv

출력
  out/reviews.csv     속성을 하나라도 언급한 리뷰 + 레시피 메타
  out/stats.txt       속성별 언급량

실행
  python 01_filter.py
  python 01_filter.py --nrows 400000     # 메모리가 부족할 때
"""

import argparse
import ast
import os
import re
import warnings

warnings.filterwarnings("ignore", message="This pattern is interpreted")
import numpy as np
import pandas as pd

import config as C

os.makedirs("out", exist_ok=True)

SPICY_INGREDIENTS = [
    "chili", "chile", "chilli", "jalapeno", "habanero", "cayenne", "serrano",
    "poblano", "chipotle", "sriracha", "tabasco", "hot sauce", "red pepper flake",
    "crushed red pepper", "pepper flakes", "harissa", "gochujang", "sambal",
    "curry paste", "wasabi", "horseradish", "peperoncini", "ancho", "guajillo",
]

# RAW_recipes.csv 의 nutrition 컬럼 순서
NUTRITION_COLS = ["calories", "fat_pdv", "sugar_pdv", "sodium_pdv",
                  "protein_pdv", "satfat_pdv", "carbs_pdv"]


def parse_nutrition(df):
    """'[51.5, 0.0, 13.0, ...]' 문자열을 컬럼 7개로 푼다."""
    def one(s):
        try:
            v = ast.literal_eval(s)
            return v if isinstance(v, list) and len(v) == 7 else [np.nan] * 7
        except Exception:
            return [np.nan] * 7

    arr = np.array([one(s) for s in df["nutrition"].fillna("")], dtype=float)
    for i, c in enumerate(NUTRITION_COLS):
        df[c] = arr[:, i]
    return df.drop(columns=["nutrition"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrows", type=int, default=0, help="리뷰 상위 N건만 (0=전체)")
    args = ap.parse_args()

    print("[1/4] 레시피 로딩 및 메타 추출...")
    rec = pd.read_csv("data/RAW_recipes.csv",
                      usecols=["id", "name", "minutes", "n_steps",
                               "n_ingredients", "ingredients", "nutrition"])
    rec = parse_nutrition(rec)

    # 매운 재료: 재료 '항목' 단위로, 단어 경계를 지켜서 센다.
    #   이전 방식의 문제
    #     · 'crushed red pepper flakes' 한 항목이 키워드 3개에 걸려 3으로 셈 (중복)
    #     · 'ancho' 가 'anchovies' 에 걸림 (오탐)
    #   has_spicy    : 매운 재료가 하나라도 있으면 1   ← 외부 검증 기본값
    #   n_spicy_ing  : 매운 재료가 들어간 '항목' 수
    spicy_rx = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in SPICY_INGREDIENTS) + r")s?\b", re.I)

    def parse_items(raw):
        """재료 목록 문자열을 항목 리스트로. 형식이 어긋나면 따옴표 안 문자열을 직접 뽑는다."""
        if not isinstance(raw, str):
            return []
        try:
            v = ast.literal_eval(raw)
            if isinstance(v, (list, tuple)):
                return [str(x) for x in v]
        except Exception:
            pass
        return [a or b for a, b in re.findall(r"'([^']+)'|\"([^\"]+)\"", raw)]

    def spicy_items(raw):
        return sum(1 for it in parse_items(raw) if spicy_rx.search(it))

    rec["n_spicy_ing"] = rec["ingredients"].apply(spicy_items)
    rec["has_spicy"] = (rec["n_spicy_ing"] > 0).astype(int)
    print(f"      레시피 {len(rec):,}")

    print("[2/4] 리뷰 로딩...")
    kw = {"usecols": ["user_id", "recipe_id", "rating", "review"]}
    if args.nrows:
        kw["nrows"] = args.nrows
    inter = pd.read_csv("data/RAW_interactions.csv", **kw)
    inter = inter.dropna(subset=["review"])
    inter["review"] = inter["review"].astype(str)
    print(f"      리뷰 {len(inter):,}")

    print("[3/4] 속성 언급 여부 표시...")
    hit_any = pd.Series(False, index=inter.index)
    counts = {}
    for k in C.KEYS:
        m = inter["review"].str.contains(C.MENTION[k])
        inter[f"m_{k}"] = m
        counts[k] = int(m.sum())
        hit_any |= m
        print(f"      {C.ko(k):<12} {counts[k]:>8,}")

    sub_m = inter["review"].str.contains(C.SUB_TRIGGER)
    inter["m_sub"] = sub_m
    counts["substitution"] = int(sub_m.sum())
    hit_any |= sub_m
    print(f"      {'대체 식재료':<12} {counts['substitution']:>8,}")

    inter["review_id"] = inter.index
    kept = inter[hit_any].copy()
    print(f"      → 하나라도 언급한 리뷰 {len(kept):,}")

    print("[4/4] 레시피 메타 결합 및 저장...")
    meta = rec[["id", "name", "minutes", "n_steps", "n_ingredients",
                "n_spicy_ing", "has_spicy"] + NUTRITION_COLS]
    kept = kept.merge(meta, left_on="recipe_id", right_on="id",
                      how="left").drop(columns=["id"])
    kept.to_csv("out/reviews.csv", index=False)

    # 객관 지표 테이블: 전체 레시피의 영양성분과 백분위(0~1).
    # 앱의 육각형에서 '이 레시피는 전체 레시피 중 당류가 상위 몇 %' 로 쓴다.
    obj = rec[["id", "name", "has_spicy", "n_spicy_ing"] + NUTRITION_COLS].rename(columns={"id": "recipe_id"})
    for c in NUTRITION_COLS:
        obj[c + "_pct"] = obj[c].rank(pct=True)
    obj.to_csv("out/recipe_objective.csv", index=False)
    print(f"      객관 지표 테이블 {len(obj):,}개 레시피 → out/recipe_objective.csv")

    lines = [f"전체 리뷰                   {len(inter):,}",
             f"속성 언급 리뷰              {len(kept):,}",
             f"레시피                      {len(rec):,}",
             "",
             "속성별 언급량"]
    for k in C.KEYS:
        lines.append(f"  {C.ko(k):<14} {counts[k]:>8,}")
    lines.append(f"  {'대체 식재료':<14} {counts['substitution']:>8,}")

    txt = "\n".join(lines)
    print("\n" + txt)
    with open("out/stats.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n→ out/reviews.csv, out/stats.txt")


if __name__ == "__main__":
    main()
