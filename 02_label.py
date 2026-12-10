"""
2단계: 리뷰 하나에서 모든 속성의 점수를 한 번에 뽑는다.

  --mode rule : 규칙 기반. 무료, 즉시.
  --mode llm  : LLM 한 번 호출로 전 속성 + 대체 식재료까지. 정확하고 커버리지가 넓다.

LLM 모드가 유리한 이유: 규칙은 속성마다 따로 검사해야 하지만
LLM은 한 번 읽고 10개 축을 동시에 채운다. 속성이 늘수록 격차가 커진다.

출력
  out/labeled_<mode>.csv   속성마다 한 컬럼, 언급이 없으면 빈 값

실행
  python 02_label.py --mode rule
  python 02_label.py --mode llm --n 3000
"""

import argparse
import json
import os
import time
import warnings
import numpy as np
import pandas as pd

# 캡처 그룹이 있는 정규식으로 str.contains 를 쓰면 경고가 뜨지만 동작은 정상이다
warnings.filterwarnings("ignore", message="This pattern is interpreted")

import config as C

MODEL = "claude-sonnet-4-6"

SYSTEM = f"""You read a single recipe review and rate what the reviewer experienced.

{C.jar_prompt()}

Also report any ingredient substitution the reviewer made:
  substitution: null, or
    {{"from": "<ingredient replaced>", "to": "<what they used>",
     "outcome": "success" | "partial" | "fail"}}
  outcome is "success" only if the review says it worked.

Return ONLY a JSON object with the axes ({", ".join(C.KEYS)}) and "substitution".
No markdown, no explanation."""


def rule_label(df, workers=None, chunk=20000):
    """리뷰를 청크로 나눠 여러 코어에서 동시에 라벨링한다."""
    from multiprocessing import Pool

    texts = df["review"].astype(str).tolist()
    chunks = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"  코어 {workers}개로 {len(chunks)}개 청크 처리 (청크당 {chunk:,}건)")

    t0 = time.time()
    parts = []
    if workers == 1:
        it = map(C.label_chunk, chunks)
    else:
        pool = Pool(workers)
        it = pool.imap(C.label_chunk, chunks)

    for i, part in enumerate(it, 1):
        parts.append(part)
        done = min(i * chunk, len(texts))
        el = time.time() - t0
        eta = el / done * (len(texts) - done)
        print(f"  {done:>9,} / {len(texts):,}  ({done/len(texts)*100:5.1f}%)  "
              f"경과 {el/60:4.1f}분  남은 {eta/60:4.1f}분", flush=True)

    if workers != 1:
        pool.close(); pool.join()

    res = pd.concat(parts, ignore_index=True)
    res.index = df.index
    for c in res.columns:
        df[c] = res[c]
    print(f"  완료 {(time.time()-t0)/60:.1f}분")
    return df


def llm_label(df):
    import anthropic
    client = anthropic.Anthropic()

    rows = []
    texts = df["review"].astype(str).tolist()
    for i, t in enumerate(texts):
        rec = {k: None for k in C.KEYS}
        rec.update({"sub_from": None, "sub_to": None, "sub_outcome": None})
        try:
            r = client.messages.create(
                model=MODEL, max_tokens=300, system=SYSTEM,
                messages=[{"role": "user", "content": t[:2000]}])
            raw = r.content[0].text.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            d = json.loads(raw)
            for k in C.KEYS:
                v = d.get(k)
                rec[k] = float(v) if isinstance(v, (int, float)) else None
            s = d.get("substitution")
            if isinstance(s, dict):
                rec["sub_from"] = s.get("from")
                rec["sub_to"] = s.get("to")
                rec["sub_outcome"] = s.get("outcome")
        except Exception as e:
            if i < 5:
                print(f"  [{i}] 실패: {e}")
        rows.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(texts)}")

    out = pd.DataFrame(rows, index=df.index)
    for c in out.columns:
        df[c] = out[c]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rule", "llm"], default="rule")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0,
                    help="사용할 코어 수 (0=자동). 메모리가 부족하면 2 정도로")
    ap.add_argument("--chunk", type=int, default=20000,
                    help="청크당 리뷰 수. 메모리가 부족하면 줄일 것")
    args = ap.parse_args()

    df = pd.read_csv("out/reviews.csv")
    if args.n:
        df = df.head(args.n).copy()
    print(f"대상 리뷰 {len(df):,}건 · 방법 {args.mode}\n")

    df = (rule_label(df, workers=args.workers or None, chunk=args.chunk)
          if args.mode == "rule"
          else llm_label(df))

    print(f"{'속성':<14}{'점수 매김':>10}{'커버리지':>10}   분포")
    print("-" * 74)
    for k in C.KEYS:
        v = df[k].dropna()
        if len(v) == 0:
            print(f"{C.ko(k):<14}{0:>10}{'0.0%':>10}")
            continue
        dist = "".join(f" {int(s):+d}:{(v == s).sum() / len(v) * 100:4.1f}%"
                       for s in [-2, -1, 0, 1, 2])
        print(f"{C.ko(k):<14}{len(v):>10,}{len(v)/len(df)*100:>9.1f}%  {dist}")

    npair = df["sub_to"].notna().sum()
    ns = df["sub_outcome"].notna().sum()
    print(f"{'대체 쌍 인식':<14}{npair:>10,}{npair/len(df)*100:>9.1f}%")
    print(f"{'  결과까지 판정':<14}{ns:>10,}{ns/len(df)*100:>9.1f}%"
          f"   (대체는 했지만 결과를 안 쓴 리뷰 {npair-ns:,}건)")

    path = f"out/labeled_{args.mode}.csv"
    df.to_csv(path, index=False)
    print(f"\n→ {path}")


if __name__ == "__main__":
    main()
