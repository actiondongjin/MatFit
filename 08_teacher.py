"""
8단계: 큰 LLM(교사)으로 학습용 정답을 만든다.

규칙이 매긴 점수로 모델을 학습시키면 모델이 규칙의 실수까지 배운다.
그래서 큰 LLM에게 리뷰 수천 건을 읽혀 정답을 만들고, 작은 모델(09)이
그걸 배우게 한다. 큰 모델의 판단을 작은 모델에 옮기는 '지식 증류'다.

한 번의 호출로 세 가지를 받는다.
  · 10개 축의 점수 (−2~+2, 언급 없으면 null)
  · 리뷰에 나온 재료 이름 — 원문 그대로. NER 학습 데이터가 된다
  · 대체 식재료 (원래 재료, 새 재료, 결과)

출력
  out/teacher.csv        학습용 (07 의 정답 시트 리뷰는 자동 제외)
  out/teacher_gold.csv   --ids-from 으로 정답 시트 리뷰만 라벨링했을 때

점수는 JAR(Just-About-Right) 5점 척도다 (config.JAR_ANCHORS).

zero-shot vs few-shot
  기본은 zero-shot: 기준 문구만 주고 판별시킨다 (학습 아님).
  --fewshot K : 사람 채점 시트에서 K건을 예시로 프롬프트에 넣는다 (역시 가중치 학습은 아님).
                쓴 예시의 review_id 는 out/fewshot_ids.json 에 저장되고,
                07 score 는 공정한 비교를 위해 이 리뷰들을 모든 방법의 평가에서 뺀다.

실행  (.env 에 OPENAI_API_KEY=... )
  python 08_teacher.py --n 20                         먼저 20건 시험
  python 08_teacher.py --n 4000                       학습용 정답 (09 가 배운다)
  python 08_teacher.py --ids-from out/gold_A.csv --out out/teacher_gold.csv                 zero-shot 평가용
  python 08_teacher.py --ids-from out/gold_A.csv --fewshot 10 --out out/teacher_gold_fs10.csv few-shot 평가용
  python 08_teacher.py --model gpt-5.4-nano           더 저렴하게
  python 08_teacher.py --provider anthropic --model <claude 모델>
  python 08_teacher.py --n 300 --mock      API 없이 파이프라인만 시험 (규칙 점수로 채움)

중간에 끊겨도 다시 실행하면 이미 받은 리뷰는 건너뛴다.
"""

import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import config as C

SYSTEM = f"""You read ONE recipe review and extract structured information.

1) Rate the reviewer's experience on each axis.
{C.jar_prompt()}

2) List every ingredient the review mentions, copied EXACTLY as written in
   the review (same spelling, same words), in order of appearance.
   Only food ingredients. Not dish names, not equipment.

3) If the reviewer substituted an ingredient, report it:
   {{"from": "<original ingredient>", "to": "<what they used>",
    "outcome": "success" | "partial" | "fail" | null}}
   outcome is null when the review does not say how it turned out.
   Otherwise substitution is null.

Return ONLY a JSON object:
{{{", ".join(f'"{k}":..' for k in C.KEYS)},
 "ingredients":[..], "substitution":..}}
No markdown, no explanation."""


DEFAULT_MODEL = {"openai": "gpt-5.4-mini", "anthropic": "claude-sonnet-5"}


def load_env():
    """.env 의 KEY=VALUE 를 환경변수로 (python-dotenv 없이)."""
    if os.path.exists(".env"):
        for line in open(".env", encoding="utf-8", errors="replace"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_client(provider):
    load_env()
    if provider == "openai":
        from openai import OpenAI
        return OpenAI()
    import anthropic
    return anthropic.Anthropic()


def gold_consensus():
    """사람 채점 시트에서 예시로 쓸 합의 라벨. 두 사람이 다르게 준 축은 뺀다."""
    def read(p):
        g = pd.read_csv(p, encoding="utf-8-sig").set_index("review_id")
        for k in C.KEYS:
            g[C.ko(k)] = pd.to_numeric(g[C.ko(k)], errors="coerce")
        return g
    A = read("out/gold_A.csv")
    B = read("out/gold_B.csv").reindex(A.index) if os.path.exists("out/gold_B.csv") else None
    rows = []
    for rid, r in A.iterrows():
        lab = {}
        for k in C.KEYS:
            a = r[C.ko(k)]
            b = B.at[rid, C.ko(k)] if B is not None else a
            if a == a and b == b and a == b:
                lab[k] = int(a)
            elif a != a and b != b:
                lab[k] = None
            else:
                lab = None          # 두 사람이 엇갈린 리뷰는 예시로 쓰지 않는다
                break
        if lab and any(v is not None for v in lab.values()):
            ing = [x.strip() for x in str(r.get("재료", "") if pd.notna(r.get("재료", "")) else "").split(";") if x.strip()]
            rows.append((rid, str(r["review"]), lab, ing))
    return rows


def fewshot_block(k, seed=7):
    """사람 채점 예시 k건으로 프롬프트 뒤에 붙일 블록을 만들고, 쓴 id 를 저장한다."""
    pool = gold_consensus()
    if len(pool) < k:
        raise SystemExit(f"!! 합의된 사람 채점 예시가 {len(pool)}건뿐입니다 (--fewshot {k} 불가)")
    rng = random.Random(seed)
    ex = rng.sample(pool, k)
    with open("out/fewshot_ids.json", "w", encoding="utf-8") as f:
        json.dump({"k": k, "ids": [int(e[0]) for e in ex]}, f)
    parts = ["", "Examples rated by human annotators (axis ratings and ingredients only):"]
    for _, text, lab, ing in ex:
        parts.append(f"Review: {text[:600]}")
        parts.append("Ratings: " + json.dumps(lab) + "   Ingredients: " + json.dumps(ing, ensure_ascii=False))
        parts.append("")
    return "\n".join(parts), {int(e[0]) for e in ex}


def parse(raw):
    raw = raw.strip().replace("```json", "").replace("```", "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    d = json.loads(m.group(0) if m else raw)
    out = {}
    for k in C.KEYS:
        v = d.get(k)
        out[k] = int(v) if isinstance(v, (int, float)) and -2 <= v <= 2 else None
    ings = d.get("ingredients") or []
    out["ingredients"] = json.dumps([str(x) for x in ings if str(x).strip()], ensure_ascii=False)
    s = d.get("substitution")
    if isinstance(s, dict):
        out["sub_from"], out["sub_to"] = s.get("from"), s.get("to")
        oc = s.get("outcome")
        out["sub_outcome"] = oc if oc in ("success", "partial", "fail") else None
    else:
        out["sub_from"] = out["sub_to"] = out["sub_outcome"] = None
    return out


def call_llm(client, provider, model, system, text, retries=4):
    for i in range(retries):
        try:
            if provider == "openai":
                r = client.chat.completions.create(
                    model=model, messages=[{"role": "system", "content": system},
                                           {"role": "user", "content": text[:3000]}])
                return parse(r.choices[0].message.content or "")
            r = client.messages.create(
                model=model, max_tokens=500, system=system,
                messages=[{"role": "user", "content": text[:3000]}])
            return parse(r.content[0].text)
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 ** i + random.random())


def mock_label(text):
    """API 없이 파이프라인을 시험할 때 쓰는 가짜 교사. 규칙 점수로 채운다.
    실제 학습에는 쓰지 말 것 — 규칙의 실수를 그대로 배운다."""
    out = {k: C.score_review(text, k) for k in C.KEYS}
    ings = [m.group(1) for m in C.SUB_ITEM_RE.finditer(text)]
    out["ingredients"] = json.dumps(ings, ensure_ascii=False)
    s = C.detect_substitution(text)
    out["sub_from"] = s["sub_from"] if s else None
    out["sub_to"] = s["sub_to"] if s else None
    out["sub_outcome"] = s["sub_outcome"] if s else None
    return out


def sample_reviews(df, n, seed=42):
    """축마다 고르게 뽑는다. 규칙이 점수를 준 리뷰와 못 준 리뷰를 반반 섞어서,
    규칙이 놓친 표현도 학습 데이터에 들어가게 한다."""
    rng = random.Random(seed)
    text = df["review"].astype(str)
    per_axis = max(1, n // (len(C.KEYS) + 1))
    picked = set()
    for k in C.KEYS:
        ids = df.index[text.str.contains(C.MENTION[k])].tolist()
        rng.shuffle(ids)
        cand = ids[: per_axis * 20]
        scored = [i for i in cand if C.score_review(text[i], k) is not None]
        s_set = set(scored)
        unscored = [i for i in cand if i not in s_set]
        picked.update(scored[: per_axis // 2])
        picked.update(unscored[: per_axis - per_axis // 2])
    sub = df.index[text.str.contains(C.SUB_TRIGGER)].tolist()
    rng.shuffle(sub)
    picked.update(sub[:per_axis])
    rest = [i for i in df.index if i not in picked]
    rng.shuffle(rest)
    picked.update(rest[: max(0, n - len(picked))])
    return df.loc[sorted(picked)[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    ap.add_argument("--model", default=None, help="기본: openai=gpt-5.4-mini")
    ap.add_argument("--fewshot", type=int, default=0, help="사람 채점 예시 K건을 프롬프트에 (0=zero-shot)")
    ap.add_argument("--workers", type=int, default=4, help="동시 요청 수")
    ap.add_argument("--out", default="out/teacher.csv")
    ap.add_argument("--ids-from", default=None, help="이 CSV 의 review_id 만 라벨링")
    ap.add_argument("--mock", action="store_true", help="API 없이 규칙으로 채워 시험")
    args = ap.parse_args()
    args.model = args.model or DEFAULT_MODEL[args.provider]

    system, fs_ids = SYSTEM, set()
    if args.fewshot:
        block, fs_ids = fewshot_block(args.fewshot)
        system = SYSTEM + "\n" + block
        print(f"few-shot 예시 {len(fs_ids)}건 사용 → out/fewshot_ids.json (07 평가에서 제외됨)")

    df = pd.read_csv("out/reviews.csv")
    if "review_id" not in df.columns:
        df["review_id"] = df.index
    df = df.set_index("review_id", drop=False)

    if args.ids_from:
        ids = pd.read_csv(args.ids_from, encoding="utf-8-sig")["review_id"].tolist()
        target = df.loc[df.index.intersection(ids)]
        target = target[~target["review_id"].isin(fs_ids)]     # 예시로 쓴 리뷰는 채점하지 않는다
    else:
        gold_ids = set()
        for g in ("out/gold_A.csv", "out/gold_B.csv"):
            if os.path.exists(g):
                gold_ids |= set(pd.read_csv(g, encoding="utf-8-sig")["review_id"])
        pool = df.drop(index=list(gold_ids & set(df.index)))
        target = sample_reviews(pool, args.n)
        if gold_ids:
            print(f"정답 시트의 리뷰 {len(gold_ids):,}건은 학습 데이터에서 제외")

    done = pd.DataFrame()
    if os.path.exists(args.out):
        done = pd.read_csv(args.out)
        target = target[~target["review_id"].isin(done["review_id"])]
        print(f"이미 라벨링된 {len(done):,}건은 건너뜀")
    mode = "MOCK" if args.mock else f"{args.provider}:{args.model} · " + (f"few-shot {args.fewshot}" if args.fewshot else "zero-shot")
    print(f"라벨링 대상 {len(target):,}건 · {mode}")
    if len(target) == 0:
        return

    client = None if args.mock else make_client(args.provider)

    keep = ["review_id", "user_id", "recipe_id", "rating", "review"]
    rows, fails, t0 = [], 0, time.time()

    def work(r):
        lab = mock_label(str(r["review"])) if args.mock else call_llm(client, args.provider, args.model, system, str(r["review"]))
        return {**{c: r[c] for c in keep}, **lab}

    def flush():
        if rows:
            out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
            out.to_csv(args.out, index=False)

    with ThreadPoolExecutor(max_workers=1 if args.mock else args.workers) as ex:
        futs = [ex.submit(work, r) for _, r in target.iterrows()]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:
                fails += 1
                if fails <= 3:
                    print(f"  실패: {str(e)[:120]}")
            if i % 100 == 0 or i == len(futs):
                flush()
                print(f"  {i:,}/{len(futs):,}  실패 {fails}  경과 {(time.time()-t0)/60:.1f}분", flush=True)

    flush()
    res = pd.read_csv(args.out)
    print(f"\n→ {args.out}  ({len(res):,}건)")
    print(f"{'축':<10}{'점수 붙음':>10}")
    for k in C.KEYS:
        print(f"{C.ko(k):<10}{res[k].notna().sum():>10,}")
    print(f"{'재료 언급':<10}{(res['ingredients'].fillna('[]') != '[]').sum():>10,}")
    print(f"{'대체':<10}{res['sub_to'].notna().sum():>10,}")


if __name__ == "__main__":
    main()
