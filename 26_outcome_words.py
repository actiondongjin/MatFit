"""
26단계: 정답(y) 단어를 데이터로 정하기 + 라벨 정확도 확인용 표본

① 결과 단어 빈도
   "줄였다" 표현 '뒤' 문장(= 정답을 읽는 곳)에 실제로 어떤 단어가 많이 나오나.
   · 바꾼 것마다 많이 나온 단어 30개 (불용어 제외)
   · 같은 단어가 일반 리뷰보다 얼마나 더 자주 나오나 (로그 오즈비, 일반 리뷰 대비 특이한 단어)
   · 후보 결과 단어 표: dry / moist / greasy / bland / rich / sweet ... 이 몇 % 리뷰에 나오나
   → "지방 줄임 결과를 퍽퍽 / 질척으로 본 게 맞나, 풍미(bland · rich)가 더 많나"를 숫자로 확인

② 라벨 확인 표본 100건 (바꾼 것 × 결과별로 고르게)
   리뷰 원문 · 바꾼 표현 · 뒤 문장 · 규칙이 붙인 라벨 → '사람 라벨' 칸을 팀이 직접 채움
   다 채워서 보내주면 규칙 라벨 일치율(정확도)을 계산

입력  out/labeled_rule.csv, data/RAW_recipes.csv (14단계와 같은 규칙을 그대로 씀)
출력  out/outcome_words.txt         ★ 요약
      out/outcome_words.csv         바꾼 것별 단어 빈도 · 로그 오즈비
      out/label_check_100.csv       사람이 채울 표본 (엑셀로 열기)
실행  python 26_outcome_words.py
      python 26_outcome_words.py --score out/label_check_100.csv   (사람 라벨을 채운 뒤 일치율 계산)
"""

import argparse
import importlib.util as _u
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
_s = _u.spec_from_file_location("tc", "14_taste_change.py"); tc = _u.module_from_spec(_s); _s.loader.exec_module(tc)

STOP = set("""a an the and or but if so to of in on at for with from by as is was were be been it its this that these those
i me my we our you your he she they them their his her im ive id i'm i've i'd it's its' just very really too also only
not no nor than then there here what which who whom when where why how all any both each few more most other some such
own same can will would should could did do does doing done had has have having am are made make making used use using
one two time recipe recipes great good like added add out up down about into over again much even still next will""".split())
CAND = {   # 후보 결과 단어 (발표 표용)
    "dry (퍽퍽)": r"\bdry\b|\bdried out\b|\bcrumbly\b|\btough\b|\brubbery\b",
    "moist (촉촉)": r"\bmoist\b|\bjuicy\b|\btender\b",
    "greasy · oily (기름짐)": r"\bgreasy\b|\boily\b|\bsoggy\b|\bmushy\b|\bwet\b|\bgummy\b",
    "bland (밍밍)": r"\bbland\b|\btasteless\b|\bflavou?rless\b|\blacked flavou?r\b",
    "rich · creamy (풍미)": r"\brich\b|\bcreamy\b|\bdecadent\b",
    "flavor · flavorful": r"\bflavou?rful\b|\bflavou?r\b",
    "sweet (단)": r"\bsweet\b|\bsweetness\b",
    "salty (짠)": r"\bsalty\b|\bsaltiness\b",
    "texture (식감)": r"\btexture\b",
    "didn't miss · couldn't tell (차이 없음)": r"did\s*n[o']?t\s+miss|could\s*n[o']?t\s+tell|no\s*one\s+(?:noticed|knew)",
}


def toks(t):
    return [w for w in re.findall(r"[a-z][a-z']+", t) if w not in STOP and len(w) > 2]


def split_after(t, rx, axis):
    m = tc.first_real(t, rx)
    if not m:
        return None, None, None
    return t[m.start():m.end()], tc.mask_mod(t[:m.start()], rx, axis), tc.mask_mod(t[m.end():], rx, axis)


def score(path):
    d = pd.read_csv(path)
    col = "사람 라벨 (부족/적당/과함/모름)"
    d = d[d[col].astype(str).str.strip().isin(["부족", "적당", "과함"])]
    if d.empty:
        raise SystemExit(f"'{col}' 칸이 비어 있습니다.")
    ok = d[col].str.strip() == d["규칙 라벨"]
    print(f"사람 라벨이 있는 표본 {len(d)}건 · 규칙 라벨 일치율 {ok.mean() * 100:.1f}%")
    for k, g in d.groupby("바꾼 것"):
        print(f"  {k}: {len(g)}건 · 일치 {(g[col].str.strip() == g['규칙 라벨']).mean() * 100:.1f}%")
    print(pd.crosstab(d["규칙 라벨"], d[col], rownames=["규칙"], colnames=["사람"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", help="사람 라벨을 채운 label_check_100.csv 경로 → 일치율 계산")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    if args.score:
        return score(args.score)

    lab = pd.read_csv("out/labeled_rule.csv", usecols=["recipe_id", "review", "name"])
    text = lab["review"].fillna("").astype(str).str.lower()
    out, wrows, samples = [], [], []

    def say(s=""):
        print(s, flush=True); out.append(str(s))

    # 일반 리뷰(아무것도 안 줄인 리뷰) 단어 빈도: 비교 기준
    any_mod = np.zeros(len(text), bool)
    for rx, *_ in tc.MODS.values():
        any_mod |= text.str.contains(rx, regex=True).to_numpy()
    base_txt = text[~any_mod]
    base_txt = base_txt.sample(min(len(base_txt), 60000), random_state=0)
    base_cnt = Counter(w for t in base_txt for w in set(toks(t)))
    nb = len(base_txt)

    say("═" * 80)
    say("정답(y) 단어 확인 — '줄였다' 표현 뒤 문장에 실제로 어떤 단어가 나오나")
    say("═" * 80)
    lab_ko = {-1: "부족", 0: "적당", 1: "과함"}
    rng = np.random.default_rng(0)
    for mod, (rx, axis, nutr, ko, lo_w, hi_w) in tc.MODS.items():
        idx = np.flatnonzero(text.str.contains(rx, regex=True).to_numpy())   # 미래형만 있는 리뷰는 split_after 에서 빠짐
        rec = []
        for i in idx:
            phrase, before, after = split_after(text.iat[i], rx, axis)
            if after is None:
                continue
            y = tc.read_outcome(after, axis)
            rec.append((i, phrase, before, after, y))
        if not rec:
            continue
        afters = [r[3] for r in rec]
        n_all = len(afters)
        labeled = [r for r in rec if r[4] is not None]
        say(f"\n── {ko} · 줄였다는 리뷰 {n_all:,}건 · 그중 뒤 문장에서 결과를 읽은 리뷰 {len(labeled):,}건 "
            f"({len(labeled) / n_all * 100:.0f}%) ──")
        # 후보 결과 단어
        say(f"  후보 결과 단어 (뒤 문장에 나온 리뷰 비율)")
        for k, r in CAND.items():
            c = sum(bool(re.search(r, a)) for a in afters)
            say(f"    {k:<38} {c / n_all * 100:5.1f}%  ({c:,}건)")
            wrows.append({"바꾼 것": ko, "종류": "후보 단어", "단어": k, "비율%": round(c / n_all * 100, 2), "건수": c})
        cnt = Counter(w for a in afters for w in set(toks(a)))
        top = cnt.most_common(30)
        say("  많이 나온 단어 30개: " + ", ".join(f"{w}({c / n_all * 100:.0f}%)" for w, c in top))
        # 일반 리뷰 대비 특이한 단어 (로그 오즈비, 5건 이상)
        lo = []
        for w, c in cnt.items():
            if c < 5:
                continue
            a, b = c + 0.5, n_all - c + 0.5
            cc, dd = base_cnt.get(w, 0) + 0.5, nb - base_cnt.get(w, 0) + 0.5
            lo.append((w, np.log(a / b) - np.log(cc / dd), c))
        lo.sort(key=lambda t: -t[1])
        say("  일반 리뷰보다 특히 많이 나온 단어 20개 (로그 오즈비): " + ", ".join(f"{w}({v:+.1f})" for w, v, _ in lo[:20]))
        for w, c in top:
            wrows.append({"바꾼 것": ko, "종류": "빈도 상위", "단어": w, "비율%": round(c / n_all * 100, 2), "건수": c})
        for w, v, c in lo[:40]:
            wrows.append({"바꾼 것": ko, "종류": "로그오즈 상위", "단어": w, "로그오즈": round(v, 2), "건수": c})
        # 라벨별 대표 단어 (각 라벨 안에서 많이 나온 단어)
        for c_ in [-1, 0, 1]:
            g = [r[3] for r in labeled if np.sign(r[4]) == c_]
            if g:
                cc_ = Counter(w for a in g for w in set(toks(a))).most_common(12)
                nm = {-1: lo_w, 0: "딱 적당", 1: hi_w}[c_]
                say(f"  y = {nm:<8} ({len(g):,}건) 자주 나온 단어: " + ", ".join(f"{w}" for w, _ in cc_))
        # 라벨 확인 표본: 결과별로 고르게
        per = max(1, args.n // 3)
        buckets = {c_: [r for r in labeled if np.sign(r[4]) == c_] for c_ in [-1, 0, 1]}
        buckets["none"] = [r for r in rec if r[4] is None]
        quota = {-1: per * 3 // 10, 1: per * 3 // 10, "none": per // 10}
        quota[0] = per - sum(quota.values())
        chosen = []
        for k_, q in quota.items():
            b = buckets[k_]
            chosen += [b[j] for j in rng.permutation(len(b))[:q]]
        if len(chosen) < per:     # 드문 결과가 모자라면 나머지 라벨 리뷰에서 채움
            ids = {r[0] for r in chosen}
            rest = [r for r in labeled if r[0] not in ids]
            chosen += [rest[j] for j in rng.permutation(len(rest))[:per - len(chosen)]]
        for i, phrase, before, after, y in chosen:
            if True:
                samples.append({"번호": len(samples) + 1, "바꾼 것": ko, "레시피": lab.at[lab.index[i], "name"],
                                "리뷰 원문": lab.at[lab.index[i], "review"], "바꾼 표현": phrase,
                                "뒤 문장(정답을 읽는 곳)": after.strip()[:400],
                                "규칙 라벨": "모름" if y is None else lab_ko[int(np.sign(y))],
                                "규칙 라벨 뜻": "결과 없음" if y is None else {-1: lo_w, 0: "딱 적당", 1: hi_w}[int(np.sign(y))],
                                "사람 라벨 (부족/적당/과함/모름)": ""})
    pd.DataFrame(wrows).to_csv("out/outcome_words.csv", index=False, encoding="utf-8-sig")
    s = pd.DataFrame(samples)
    s = s.sample(frac=1, random_state=1).reset_index(drop=True); s["번호"] = range(1, len(s) + 1)
    s.to_csv("out/label_check_100.csv", index=False, encoding="utf-8-sig")
    say(f"\n라벨 확인 표본 {len(s)}건 → out/label_check_100.csv")
    say("  '사람 라벨' 칸에 부족 / 적당 / 과함 / 모름 중 하나를 적고 → python 26_outcome_words.py --score out/label_check_100.csv")
    say("  (규칙 라벨 칸은 가리고 채점하면 더 공정함)")
    open("out/outcome_words.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("→ out/outcome_words.txt")


if __name__ == "__main__":
    main()