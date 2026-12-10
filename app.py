"""
데모 + 분석 대시보드

  탭 1  추천        레시피를 육각형으로. 리뷰에서 뽑은 맛(주관)과 영양성분(객관)을 한 그림에
  탭 2  대체 식재료  무엇을 무엇으로 바꾸면 통하는가
  탭 3  분석 결과    03·04·07·09·11 단계가 만든 결과
  탭 4  물어보기      LLM이 우리 분석 결과(도구)를 불러 대화로 답한다

맛 표현은 소비자 관능검사 표준인 JAR 5점 척도(jar.py)를 쓴다.

내 기준은 닉네임별로 out/profiles/<닉네임>.json 에 저장된다.
다음에 같은 닉네임으로 들어오면 그대로 불러온다.

실행: py -m streamlit run app.py
"""

import json
import math
import os
import re
import time

import pandas as pd
import streamlit as st

import config as C
import jar as J

st.set_page_config(page_title="내 입맛 레시피", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;600;700&display=swap');
  @import url('https://fonts.googleapis.com/css2?family=Jua&display=swap');
  :root{ --paper:#F2F1EC; --ink:#22201D; --rule:#DCD8D0; --soft:#7A7168;
         --mild:#3F7F6B; --warm:#D99A1F; --hot:#B0301C; }
  .stApp{ background:var(--paper); }
  header[data-testid="stHeader"]{ background:transparent; }
  #MainMenu, footer{ visibility:hidden; }
  .block-container{ padding-top:2.2rem; max-width:1180px; }
  html, body, [class*="css"]{ font-family:'IBM Plex Sans KR',system-ui,sans-serif; color:var(--ink); }
  h1,h2,h3,h4{ font-family:'IBM Plex Sans KR',sans-serif !important; letter-spacing:-.01em; }
  .masthead{ border-bottom:1px solid var(--rule); padding-bottom:1.1rem; margin-bottom:1.5rem; }
  .masthead h1{ font-size:2.05rem; margin:0; font-weight:700; }
  .masthead p{ margin:.35rem 0 0; color:var(--soft); font-size:.95rem; }
  .row{ display:flex; align-items:center; gap:14px; margin:.55rem 0; }
  .row .nm{ width:96px; font-size:.88rem; color:#4A423C; text-align:right; flex:none; }
  .row .tr{ position:relative; flex:1; height:16px; border-radius:8px;
            background:linear-gradient(90deg,#3F7F6B 0%,#7FA86A 30%,#D99A1F 55%,#CF6B22 78%,#B0301C 100%); }
  .row .tk{ position:absolute; top:-6px; width:2px; height:28px; background:var(--ink); opacity:.32; }
  .row .dt{ position:absolute; top:50%; width:18px; height:18px; border-radius:50%;
            background:#fff; border:3px solid var(--ink); transform:translate(-50%,-50%); }
  .row .vl{ width:150px; font-size:.84rem; color:var(--soft); flex:none; }
  .row .vl b{ color:var(--ink); }
  .memo{ background:#E6E4DC; border-radius:8px; padding:.65rem .85rem; font-size:.86rem; color:#4A423C; }
  .quote{ border-left:2px solid var(--rule); padding:.15rem 0 .15rem .8rem; margin:.45rem 0; font-size:.86rem; color:#4A423C; }
  .chip{ display:inline-block; min-width:2.2rem; text-align:center; padding:.05rem .4rem; border-radius:4px;
         margin-right:.4rem; font-size:.72rem; font-weight:700; color:#fff; }
  .legend{ display:flex; gap:22px; font-size:.84rem; color:#4A423C; margin:.2rem 0 .6rem; }
  .legend span{ display:inline-flex; align-items:center; gap:6px; }
  .sw{ display:inline-block; width:22px; height:10px; border-radius:2px; }
  .stButton>button{ border:1px solid var(--rule); background:#fff; color:var(--ink);
                    border-radius:6px; font-size:.84rem; padding:.4rem .2rem; width:100%; }
  .stButton>button:hover{ border-color:var(--ink); }

  /* 영양성분 카드 · 육각형의 영양 축과 같은 초록 */
  .ncard{ background:#FBFAF6; border:1px solid #DCD8D0; border-radius:24px; padding:1.2rem 1.4rem; margin:1rem 0;
          box-shadow:0 1px 2px rgba(34,32,29,.04),0 10px 30px rgba(34,32,29,.05); }
  .ncard .ntitle{ font-family:'Jua',sans-serif; font-size:1.4rem; color:#22201D; }
  .ncard .nsub{ color:#7A7168; font-size:.9rem; margin:.1rem 0 .8rem; }
  .ngrid{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.7rem; }
  .ntile{ background:#E5EFEA; border-radius:18px; padding:.9rem 1rem; }
  .ntile .l{ font-size:.86rem; font-weight:800; color:#2F6B58; }
  .ntile .v{ font-family:'Jua',sans-serif; font-size:1.6rem; margin:.15rem 0; color:#22201D; white-space:nowrap; }
  .ntile .v .u{ font-family:'IBM Plex Sans KR',sans-serif; font-size:.8rem; font-weight:700; color:#5E5650; margin-left:.2rem; }
  .ntile .d{ font-size:.8rem; color:#5E5650; }
  .ntile .bar{ height:7px; background:#C9DDD3; border-radius:4px; margin-top:.5rem; overflow:hidden; }
  .ntile .bar div{ height:100%; background:#3F7F6B; border-radius:4px; }

  /* 슬라이더 · 선택 태그 · 탭: Streamlit 기본 형광 빨강(#FF4B4B)을 차분한 빨강(#C8372D)으로 */
  [data-testid="stSlider"] [role="group"] > div[data-orientation] > div:first-child{ filter:brightness(.78); }
  [data-testid="stSlider"] [role="group"] div[style*="left"]{ background-color:#C8372D !important; box-shadow:none !important; }
  [data-testid="stSliderThumbValue"], [data-testid="stSlider"] [role="group"] div[style*="left"] *{ color:#C8372D !important; }
  [data-testid="stMultiSelect"] [data-tag], [data-baseweb="tag"]{ background-color:#C8372D !important; }
  .stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"]{ background-color:#C8372D !important; }
  .stTabs [role="tab"][aria-selected="true"], .stTabs [role="tab"][aria-selected="true"] p,
  .stTabs [data-baseweb="tab"][aria-selected="true"] p{ color:#C8372D !important; }
</style>
""", unsafe_allow_html=True)


def read_text(path):
    for enc in ("utf-8", "cp949", "euc-kr"):
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


@st.cache_data
def load():
    strengths = {}
    for k in C.KEYS:
        p = f"out/strength_{k}.csv"
        if os.path.exists(p):
            d = pd.read_csv(p)
            if len(d):
                strengths[k] = d.set_index("recipe_id")["strength"].to_dict()
    obj = pd.read_csv("out/recipe_objective.csv") if os.path.exists("out/recipe_objective.csv") else None
    labeled = None
    for p in ("out/labeled_model.csv", "out/labeled_rule.csv"):
        if os.path.exists(p):
            labeled = pd.read_csv(p, usecols=lambda c: c in ["recipe_id", "review"] + C.KEYS)
            break
    summary = pd.read_csv("out/summary.csv") if os.path.exists("out/summary.csv") else None
    pairs = pd.read_csv("out/substitution_pairs.csv") if os.path.exists("out/substitution_pairs.csv") else None

    # 검색용 레시피 목록: 객관 지표 테이블(전체 레시피)이 있으면 그걸, 없으면 맛 점수가 있는 레시피만
    if obj is not None:
        pool = obj[["recipe_id", "name"]].copy()
    else:
        names = {}
        for k in C.KEYS:
            p = f"out/strength_{k}.csv"
            if os.path.exists(p):
                d = pd.read_csv(p)
                names.update(dict(zip(d["recipe_id"], d.get("name", d["recipe_id"]))))
        pool = pd.DataFrame({"recipe_id": list(names), "name": list(names.values())})
    pool["n_taste"] = pool["recipe_id"].map(lambda r: sum(r in strengths[k] for k in strengths))
    return strengths, obj, labeled, summary, pairs, pool


strengths, obj, labeled, summary, pairs, pool = load()
AVAIL = [k for k in C.KEYS if k in strengths]

# ─────────────────────────────────────────────────────────────
# 사용자 프로필 저장 · 불러오기
# ─────────────────────────────────────────────────────────────
PROFILE_DIR = "out/profiles"


def safe_name(n):
    return re.sub(r"[^0-9A-Za-z가-힣_-]", "", n or "")[:30]


def load_profile(nick):
    p = os.path.join(PROFILE_DIR, safe_name(nick) + ".json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return None


def save_profile(nick):
    if not safe_name(nick):
        return
    os.makedirs(PROFILE_DIR, exist_ok=True)
    data = {"base": {k: st.session_state.get(f"s_{k}", 0.0) for k in C.KEYS},
            "adj": st.session_state.get("adj", {}),
            "history": st.session_state.get("history", [])[-50:],
            "updated": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(data, open(os.path.join(PROFILE_DIR, safe_name(nick) + ".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────
# 육각형 차트
# ─────────────────────────────────────────────────────────────
def radar_svg(axes, size=500):
    """axes: [(이름, 레시피 반지름 0~1 또는 None, 나 반지름, 값 표시, 객관 여부)]"""
    n = len(axes)
    cx, cy, R = size / 2, size / 2 + 6, size * 0.33
    ang = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]
    pt = lambda i, r: (cx + R * r * math.cos(ang[i]), cy + R * r * math.sin(ang[i]))
    poly = lambda rs: " ".join(f"{pt(i, r)[0]:.1f},{pt(i, r)[1]:.1f}" for i, r in enumerate(rs))
    g = [f'<svg viewBox="0 0 {size} {size + 12}" width="100%" style="max-width:{size}px" '
         f'role="img" aria-label="레시피 육각형 차트">']
    for lv in (0.25, 0.5, 0.75, 1.0):
        g.append(f'<polygon points="{poly([lv] * n)}" fill="none" stroke="#DCD8D0" stroke-width="{1.6 if lv == 1 else 1}"/>')
    for i in range(n):
        x, y = pt(i, 1)
        g.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#DCD8D0"/>')
    rec = [a[1] if a[1] is not None else 0 for a in axes]
    me = [a[2] if a[2] is not None else 0 for a in axes]
    g.append(f'<polygon points="{poly(rec)}" fill="none" stroke="#7A7168" stroke-width="2" stroke-dasharray="6 5"/>')
    g.append(f'<polygon points="{poly(me)}" fill="#B0301C" fill-opacity="0.16" stroke="#B0301C" stroke-width="2.5"/>')
    for i, a in enumerate(axes):
        if a[2] is not None:
            x, y = pt(i, a[2])
            g.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{"#3F7F6B" if a[4] else "#B0301C"}"/>')
        lx, ly = pt(i, 1.22)
        anchor = "middle" if abs(lx - cx) < 10 else ("start" if lx > cx else "end")
        col = "#2F6B58" if a[4] else "#22201D"
        miss = a[1] is None
        g.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="15" font-weight="700" '
                 f'fill="{"#A09889" if miss else col}" font-family="IBM Plex Sans KR, sans-serif">{a[0]}</text>')
        g.append(f'<text x="{lx:.1f}" y="{ly + 18:.1f}" text-anchor="{anchor}" font-size="13" fill="#7A7168" '
                 f'font-family="IBM Plex Sans KR, sans-serif">{a[3]}</text>')
    g.append("</svg>")
    return "".join(g)


def word_for(k, p):
    """내 기준으로 본 세기를 JAR 5점 문구로."""
    return J.jar_label(p)


FB_ETA = 0.3   # 피드백 한 번에 기준을 얼마나 움직일지


def apply_feedback(k, j, p, rname):
    """먹어본 JAR 응답 j 와 예측 p 의 차이만큼 내 기준(tolerance)을 옮긴다.
    예측 = 레시피 강도 − 내 기준 이므로, 실제가 더 셌으면(j > p) 기준을 내린다."""
    adj = st.session_state.setdefault("adj", {})
    adj[k] = round(max(-2.0, min(2.0, adj.get(k, 0.0) - FB_ETA * (j - p))), 2)
    st.session_state.setdefault("history", []).append(
        {"recipe": rname, "axis": k, "jar": int(j), "pred": round(float(p), 2),
         "t": time.strftime("%m-%d %H:%M")})


def pos(v):
    return min(max((v + 2) / 4 * 100, 2), 98)


NUT_EMO = {"calories": "🔥", "sugar_pdv": "🍬", "sodium_pdv": "🧂", "fat_pdv": "🥑"}


def nut_tiles(orow):
    """영양성분 4가지를 타일로. 값과 전체 레시피 중 위치(백분위)를 함께 보여준다."""
    out = []
    for key, v in C.OBJECTIVE.items():
        col, unit = v["column"], v["unit"]
        lab = f'{NUT_EMO.get(key, "")} {v["ko"]}'
        if orow is None or pd.isna(orow.get(col)):
            out.append(f'<div class="ntile"><div class="l">{lab}</div><div class="v">—</div>'
                       f'<div class="d">정보 없음</div></div>')
            continue
        pct = float(orow[col + "_pct"])
        much = "많은" if pct >= 0.5 else "적은"
        out.append(f'<div class="ntile"><div class="l">{lab}</div>'
                   f'<div class="v">{orow[col]:.0f}<span class="u">{unit}</span></div>'
                   f'<div class="d">{much} 편 · 상위 {100 - pct * 100:.0f}%</div>'
                   f'<div class="bar"><div style="width:{pct * 100:.0f}%"></div></div></div>')
    return '<div class="ngrid">' + "".join(out) + "</div>"


# ─────────────────────────────────────────────────────────────
st.markdown('<div class="masthead"><h1>같은 레시피, 다른 경험</h1>'
            '<p>리뷰에서 뽑은 맛과 영양성분을 한 그림에, 내 기준으로 다시 읽습니다</p></div>',
            unsafe_allow_html=True)

if pool is None or len(pool) == 0:
    st.info("분석 결과가 없습니다. 01_filter.py → 02_label.py → 03_fit.py 순서로 먼저 돌려주세요.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["  추천  ", "  대체 식재료  ", "  분석 결과  ", "  물어보기  "])
# 세션 기본값 (탭 1 위젯보다 먼저 필요한 값)
st.session_state.setdefault("adj", {})
st.session_state.setdefault("history", [])
for _k in AVAIL:
    st.session_state.setdefault(f"s_{_k}", 0.0)

# ─────────────────────────────────────────────────────────────
# 탭 2 · 대체 식재료
# ─────────────────────────────────────────────────────────────
with tab2:
    if pairs is None or len(pairs) == 0:
        st.info("대체 식재료 분석 결과가 없습니다. `py 05_substitution.py` 를 먼저 돌리세요.")
    else:
        st.markdown("#### 무엇을 무엇으로 바꾸면 통하는가")
        st.caption("리뷰에서 실제로 시도된 대체만 모았습니다. "
                   "괄호는 95% 신뢰구간이고, 사례가 적을수록 넓어집니다.")

        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            want = st.selectbox("바꾸고 싶은 재료",
                                ["전체"] + sorted(pairs["sub_from"].dropna().unique().tolist()))
        view = pairs if want == "전체" else pairs[pairs["sub_from"] == want]
        view = view.sort_values("성공률", ascending=False)

        for _, r in view.head(15).iterrows():
            ok = r["성공률"]
            color = "#3F7F6B" if ok >= 0.65 else "#D99A1F" if ok >= 0.4 else "#B0301C"
            verdict = "통함" if ok >= 0.65 else "반반" if ok >= 0.4 else "권하지 않음"
            st.markdown(
                f'<div class="row"><div class="nm">{r["sub_from"]}</div>'
                f'<div class="tr" style="background:#E6E4DC">'
                f'<div style="position:absolute; left:0; top:0; height:18px; '
                f'width:{ok*100:.1f}%; border-radius:9px; background:{color}"></div></div>'
                f'<div class="vl">→ <b>{r["sub_to"]}</b></div>'
                f'<div class="vl" style="width:170px">{verdict} · {ok:.0%} '
                f'[{r["하한"]:.0%}–{r["상한"]:.0%}] n={int(r["사례수"])}</div></div>',
                unsafe_allow_html=True)

        if os.path.exists("out/fig_sub_bias.png"):
            st.divider()
            st.markdown("###### 리뷰어마다 후한 정도가 다르다")
            st.caption("누구는 무엇을 바꿔도 잘 됐다고 씁니다. "
                       "맛 축의 기준선 보정과 같은 문제가 여기서도 나타납니다.")
            st.image("out/fig_sub_bias.png", width=520)

    # ── 별점 기반 효과 (06 단계) ───────────────────────────
    if os.path.exists("out/sub_rating_pairs.csv"):
        st.divider()
        st.markdown("#### 글이 아니라 별점으로 보면")
        st.caption("대체한 사람 대부분은 결과를 글로 쓰지 않습니다. 망한 사람은 대체 얘기 없이 "
                   "별점만 낮게 줍니다. 그래서 레시피 기본 별점과 리뷰어의 평소 성향을 뺀 뒤, "
                   "대체한 리뷰가 예상보다 몇 점 낮았는지를 봅니다.")
        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            if os.path.exists("out/fig_sub_outcome_check.png"):
                st.image("out/fig_sub_outcome_check.png", width=440)
        with c2:
            if os.path.exists("out/sub_rating.txt"):
                head = read_text("out/sub_rating.txt").split("── 별점을")[0]
                st.code(head.strip(), language=None)
        if os.path.exists("out/fig_sub_rating.png"):
            st.image("out/fig_sub_rating.png", width=720)
        sr = pd.read_csv("out/sub_rating_pairs.csv")
        st.dataframe(sr, hide_index=True, width="stretch")

# ─────────────────────────────────────────────────────────────
# 탭 3 · 분석 결과
# ─────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### 어떤 속성이 개인화 가능한가")
    st.caption("막대가 오른쪽(초록)이면 보정 모델이 전체 평균보다 나았다는 뜻입니다. "
               "개선의 대부분은 레시피 강도에서 오며, 리뷰어 보정의 추가 효과는 표의 '레시피만'과 '보정'을 비교해 보세요.")
    if os.path.exists("out/fig_summary.png"):
        st.image("out/fig_summary.png", width=680)
    if summary is not None:
        cols = [c for c in ["속성", "리뷰", "리뷰어", "레시피", "전체평균", "레시피만",
                            "보정", "기준선대비%", "검증대상", "검증상관", "상태"]
                if c in summary.columns]
        st.dataframe(summary[cols], hide_index=True, width="stretch")

    st.divider()
    st.markdown("#### 추출한 값이 실제 레시피 데이터와 맞는가")
    st.caption("단맛은 당류, 짠맛은 나트륨, 난이도는 조리 단계 수와 대조했습니다. "
               "리뷰에서 뽑은 숫자가 허구가 아니라는 독립적인 증거입니다.")
    if os.path.exists("out/fig_validation.png"):
        st.image("out/fig_validation.png", width=680)

    st.divider()
    st.markdown("#### 속성마다 신호가 있는가")
    st.caption("ICC가 점선보다 낮으면 그 속성은 레시피마다 다르지 않다는 뜻이고, "
               "추출 규칙을 고쳐야 합니다.")
    c3, c4 = st.columns([1.1, 1], gap="large")
    with c3:
        if os.path.exists("out/fig_icc.png"):
            st.image("out/fig_icc.png", width=560)
    with c4:
        if os.path.exists("out/diagnose.txt"):
            st.code(read_text("out/diagnose.txt"), language=None)

    st.divider()
    st.markdown("#### 사용자 기준선 분포")
    st.caption("퍼져 있을수록 '사람마다 기준이 다르다'는 전제가 성립합니다.")
    if os.path.exists("out/fig_baselines.png"):
        st.image("out/fig_baselines.png", width=880)

    if os.path.exists("out/stats.txt"):
        st.divider()
        st.markdown("###### 데이터 규모")
        st.code(read_text("out/stats.txt"), language=None)

    # ── JAR 페널티 분석 (11 단계) ─────────────────────────────
    if os.path.exists("out/penalty.csv"):
        st.divider()
        st.markdown("#### 맛이 과하거나 부족하면 별점이 얼마나 깎이나 (JAR 페널티 분석)")
        st.caption("소비자 관능검사의 표준 분석입니다. '딱 좋음' 리뷰보다 별점이 몇 점 낮은지(감점)와 "
                   "그 그룹의 비율을 함께 봅니다. 비율 20% 이상이면서 감점이 유의하면 개선 우선순위입니다.")
        c5, c6 = st.columns([1.1, 1], gap="large")
        with c5:
            if os.path.exists("out/fig_penalty.png"):
                st.image("out/fig_penalty.png", width=560)
        with c6:
            st.dataframe(pd.read_csv("out/penalty.csv"), hide_index=True, width="stretch")

    # ── 학습 모델 비교 (07·09 단계) ───────────────────────────
    extra = [("사람 채점 기준 방법 비교", "out/compare.txt"),
             ("맛 점수 분류기 학습 결과", "models/scorer/report.txt"),
             ("재료 NER 학습 결과", "models/ner/report.txt")]
    if any(os.path.exists(p) for _, p in extra):
        st.divider()
        st.markdown("#### 규칙 vs 학습 모델")
        for title, p in extra:
            if os.path.exists(p):
                st.markdown(f"###### {title}")
                st.code(read_text(p), language=None)


# ─────────────────────────────────────────────────────────────
# 탭 4 · 물어보기 (LLM + 우리 분석 결과를 도구로)
#   LLM은 질문을 이해하고 설명만 한다. 숫자는 전부 아래 도구 함수가 우리 결과 파일에서 꺼낸다.
# ─────────────────────────────────────────────────────────────
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

CHAT_SYSTEM = f"""너는 레시피 맛 개인화 서비스의 도우미다. 한국어로 짧고 친절하게 답한다.

규칙
- 숫자(맛 세기, 기준, 영양성분, 대체 효과)는 반드시 도구 결과만 쓴다. 지어내지 않는다.
- 맛 표현은 JAR 5점 척도를 쓴다: {", ".join(f"{v:+d} {t}" for v, t in J.JAR_LABELS.items())}.
  "나에게"의 세기 = 레시피 강도 − 내 기준. 도구가 주는 jar_label 을 그대로 쓴다.
- 레시피 데이터는 영어(Food.com)다. 한국어 요리명은 영어 키워드로 바꿔 search_recipes 를 부른다.
- 도구 결과에 값이 없으면("리뷰 부족") 모른다고 말한다.
- 사용자가 '실제로 만들어 먹어본 경험'을 말할 때만 record_feedback 을 부르고, 그 말을 JAR 점수로 바꾼다
  (예: "좀 짰어요" → salty +1, "하나도 안 매웠어요" → spicy −2). 기록했다고 알려준다.
- 대체 식재료는 '글 성공률'보다 '별점 효과'를 우선 근거로 쓰고, 사례 수가 적으면(10건 안팎) 그렇다고 말한다."""

AXIS_DOC = ", ".join(f"{k}({C.ko(k)})" for k in AVAIL) or "없음"
CHAT_TOOLS = [
    {"type": "function", "function": {
        "name": "search_recipes",
        "description": "레시피 이름으로 검색한다(영어). 맛 점수가 있는 레시피가 먼저 나온다.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "영어 키워드, 예: chili, kimchi stew"},
            "limit": {"type": "integer", "default": 8}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_recipe_profile",
        "description": "레시피 하나의 맛 축별 강도·내 기준·나에게의 JAR 세기, 영양성분 백분위를 준다.",
        "parameters": {"type": "object", "properties": {
            "recipe_id": {"type": "integer"}}, "required": ["recipe_id"]}}},
    {"type": "function", "function": {
        "name": "get_my_profile",
        "description": "현재 사용자의 축별 기준(높을수록 그 맛을 강하게 견딤)과 피드백 기록 수.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_substitutions",
        "description": "재료 하나를 다른 것으로 바꾼 리뷰 분석 결과(글 성공률, 별점 효과).",
        "parameters": {"type": "object", "properties": {
            "ingredient": {"type": "string", "description": "바꾸고 싶은 재료(영어), 예: butter"}},
            "required": ["ingredient"]}}},
    {"type": "function", "function": {
        "name": "record_feedback",
        "description": f"사용자가 실제로 먹어본 맛을 JAR 점수로 기록해 기준에 반영한다. axis 는 {AXIS_DOC} 중 하나.",
        "parameters": {"type": "object", "properties": {
            "recipe_id": {"type": "integer"},
            "axis": {"type": "string"},
            "jar": {"type": "integer", "enum": J.JAR_VALUES}},
            "required": ["recipe_id", "axis", "jar"]}}},
]


@st.cache_data
def load_sub_rating():
    p = "out/sub_rating_pairs.csv"
    return pd.read_csv(p) if os.path.exists(p) else None


def _num(v, nd=2):
    try:
        f = float(v)
        return None if f != f else round(f, nd)
    except (TypeError, ValueError):
        return None


def current_tol():
    return {k: float(st.session_state.get(f"s_{k}", 0.0)) + float(st.session_state.get("adj", {}).get(k, 0.0))
            for k in AVAIL}


def recipe_name(rid):
    m = pool[pool["recipe_id"] == rid]
    return str(m.iloc[0]["name"]) if len(m) else None


def tool_search_recipes(query, limit=8):
    h = pool[pool["name"].fillna("").str.contains(str(query), case=False, regex=False)] \
        .sort_values("n_taste", ascending=False).head(max(1, min(int(limit or 8), 15)))
    return [{"recipe_id": int(r.recipe_id), "name": r.name, "taste_axes_available": int(r.n_taste)}
            for r in h.itertuples()]


def tool_get_recipe_profile(recipe_id):
    rid = int(recipe_id)
    name = recipe_name(rid)
    if name is None:
        return {"error": "없는 recipe_id"}
    tol = current_tol()
    taste = []
    for k in AVAIL:
        s = strengths[k].get(rid)
        if s is None:
            taste.append({"axis": k, "axis_ko": C.ko(k), "status": "리뷰 부족"})
        else:
            p = s - tol[k]
            taste.append({"axis": k, "axis_ko": C.ko(k), "recipe_strength": _num(s),
                          "my_tolerance": _num(tol[k]), "for_me": _num(p), "jar_label": J.jar_label(p)})
    nut = []
    if obj is not None:
        o = obj[obj["recipe_id"] == rid]
        if len(o):
            o = o.iloc[0]
            for v in C.OBJECTIVE.values():
                if pd.notna(o.get(v["column"])):
                    nut.append({"name": v["ko"], "value": _num(o[v["column"]], 1), "unit": v["unit"],
                                "top_percent": _num(100 - float(o[v["column"] + "_pct"]) * 100, 0)})
    n_rev = int((labeled["recipe_id"] == rid).sum()) if labeled is not None else None
    return {"recipe_id": rid, "name": name, "reviews_used": n_rev, "taste": taste, "nutrition": nut}


def tool_get_my_profile():
    tol = current_tol()
    return {"nickname": st.session_state.get("nick") or None,
            "tolerance": {C.ko(k): _num(v) for k, v in tol.items()},
            "feedback_count": len(st.session_state.get("history", []))}


def tool_get_substitutions(ingredient):
    ing = str(ingredient).strip().lower()
    res = {"ingredient": ing, "text_success": [], "rating_effect": []}
    if pairs is not None and len(pairs):
        t = pairs[pairs["sub_from"].fillna("").str.lower().str.contains(ing, regex=False)].head(8)
        res["text_success"] = [{"from": r.sub_from, "to": r.sub_to, "success_rate": _num(r["성공률"]),
                                "ci": [_num(r["하한"]), _num(r["상한"])], "n": int(r["사례수"])}
                               for _, r in t.iterrows()]
    sr = load_sub_rating()
    if sr is not None and len(sr):
        t = sr[sr["sub_from"].fillna("").str.lower().str.contains(ing, regex=False)] \
            .sort_values("별점효과", ascending=False).head(8)
        res["rating_effect"] = [{"from": r.sub_from, "to": r.sub_to, "star_effect": _num(r["별점효과"], 3),
                                 "ci": [_num(r["하한"]), _num(r["상한"])], "n": int(r["사례수"])}
                                for _, r in t.iterrows()]
    if not res["text_success"] and not res["rating_effect"]:
        res["note"] = "이 재료의 대체 사례가 충분하지 않음"
    return res


def tool_record_feedback(recipe_id, axis, jar):
    rid = int(recipe_id)
    k = next((x for x in AVAIL if axis in (x, C.ko(x))), None)
    if k is None:
        return {"error": f"알 수 없는 축: {axis}"}
    s = strengths[k].get(rid)
    if s is None:
        return {"error": "이 레시피는 그 축의 점수가 없어 기준에 반영할 수 없음"}
    j = int(max(-2, min(2, int(jar))))
    before = current_tol()[k]
    p = s - before
    apply_feedback(k, j, p, recipe_name(rid) or str(rid))
    save_profile(st.session_state.get("nick"))
    return {"axis_ko": C.ko(k), "predicted": J.jar_label(p), "reported": J.JAR_LABELS[j],
            "tolerance_before": _num(before), "tolerance_after": _num(current_tol()[k]),
            "saved": bool(safe_name(st.session_state.get("nick")))}


TOOL_FUNCS = {"search_recipes": tool_search_recipes, "get_recipe_profile": tool_get_recipe_profile,
              "get_my_profile": tool_get_my_profile, "get_substitutions": tool_get_substitutions,
              "record_feedback": tool_record_feedback}


def run_tool(name, args_json):
    try:
        args = json.loads(args_json or "{}")
        out = TOOL_FUNCS[name](**args)
    except Exception as e:                      # 도구 오류는 LLM에게 그대로 알려서 다시 시도하게 한다
        out = {"error": f"{type(e).__name__}: {e}"}
    return json.dumps(out, ensure_ascii=False, default=str)


def load_env():
    """.env 의 KEY=VALUE 를 환경변수로 (python-dotenv 없이)."""
    if os.path.exists(".env"):
        for line in read_text(".env").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def llm_client():
    load_env()
    if not os.getenv("OPENAI_API_KEY"):
        return None, ".env 에 OPENAI_API_KEY 를 넣어주세요."
    try:
        from openai import OpenAI
    except ImportError:
        return None, "`pip install openai` 로 OpenAI 패키지를 설치해주세요."
    return OpenAI(), None


def chat_turn(client, history, user_text, max_steps=6):
    """도구 호출이 끝날 때까지 돌리고 (답변, 사용한 도구 목록)을 돌려준다."""
    msgs = [{"role": "system", "content": CHAT_SYSTEM}] + \
           [{"role": m["role"], "content": m["content"]} for m in history] + \
           [{"role": "user", "content": user_text}]
    used = []
    for _ in range(max_steps):
        r = client.chat.completions.create(model=LLM_MODEL, messages=msgs, tools=CHAT_TOOLS)
        m = r.choices[0].message
        if not m.tool_calls:
            return m.content or "", used
        msgs.append({"role": "assistant", "content": m.content or "",
                     "tool_calls": [{"id": tc.id, "type": "function",
                                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                    for tc in m.tool_calls]})
        for tc in m.tool_calls:
            res = run_tool(tc.function.name, tc.function.arguments)
            used.append({"tool": tc.function.name, "args": tc.function.arguments, "result": res})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": res})
    return "도구를 너무 많이 불러서 멈췄어요. 질문을 조금 더 구체적으로 해주세요.", used


with tab4:
    st.markdown("#### 내 입맛으로 물어보기")
    st.caption("LLM이 질문을 이해하고, 맛 세기·영양성분·대체 효과는 우리 분석 결과에서 그대로 가져와 답합니다. "
               "추천 탭에서 정한 내 기준을 씁니다.")
    st.session_state.setdefault("chat", [])
    client, err = llm_client()
    if err:
        st.info(err)
    box = st.container(height=520)
    with box:
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("tools"):
                    with st.expander(f"사용한 데이터 {len(m['tools'])}건"):
                        for t in m["tools"]:
                            st.code(f"{t['tool']}({t['args']})\n→ {t['result'][:1500]}", language=None)
    q = st.chat_input("예: 매운 거 잘 못 먹는데 chili 레시피 중에 괜찮은 거 있어?", disabled=client is None)
    if q and client is not None:
        try:
            with st.spinner("우리 데이터에서 찾는 중…"):
                ans, used = chat_turn(client, st.session_state.chat, q)
        except Exception as e:
            ans, used = f"LLM 호출에 실패했어요: {type(e).__name__}: {e}", []
        st.session_state.chat += [{"role": "user", "content": q},
                                  {"role": "assistant", "content": ans, "tools": used}]
        st.rerun()
    if st.session_state.chat and st.button("대화 지우기"):
        st.session_state.chat = []
        st.rerun()


# 탭 1은 맨 마지막에 그린다: 검색 결과가 없을 때 st.stop()을 써도 다른 탭이 사라지지 않게
# ─────────────────────────────────────────────────────────────
# 탭 1 · 추천
# ─────────────────────────────────────────────────────────────
with tab1:
    if "adj" not in st.session_state:
        st.session_state.adj = {}
    if "history" not in st.session_state:
        st.session_state.history = []

    left, right = st.columns([1, 1.9], gap="large")

    with left:
        st.markdown("#### 내 프로필")
        nick = st.text_input("닉네임", key="nick", placeholder="닉네임을 넣으면 기준이 저장됩니다")
        if nick and st.session_state.get("loaded_nick") != nick:
            prof = load_profile(nick)
            st.session_state.loaded_nick = nick
            if prof:
                for k, v in prof.get("base", {}).items():
                    st.session_state[f"s_{k}"] = float(v)
                st.session_state.adj = prof.get("adj", {})
                st.session_state.history = prof.get("history", [])
                st.toast(f"{nick}님의 기준을 불러왔습니다 ({prof.get('updated', '')})")
                st.rerun()

        st.markdown("#### 내 기준")
        st.caption("왼쪽은 약한 걸 선호, 오른쪽은 강한 것도 잘 견딤")
        for k in AVAIL:
            st.session_state.setdefault(f"s_{k}", 0.0)      # 값은 세션에만 두고 슬라이더엔 key 만 준다
            st.slider(C.ko(k), -2.0, 2.0, step=0.1, key=f"s_{k}",
                      help=f"낮음 = {C.BIPOLAR[k]['low']} / 높음 = {C.BIPOLAR[k]['high_ko']}")
        if not AVAIL:
            st.caption("리뷰 기반 맛 점수가 아직 없습니다. 영양성분만 표시합니다.")
        if nick and st.button("내 기준 저장"):
            save_profile(nick)
            st.toast("저장했습니다")

        st.markdown("#### 육각형에 넣을 축")
        choices = [f"맛 · {C.ko(k)}" for k in AVAIL] + \
                  ([f"영양 · {v['ko']}" for v in C.OBJECTIVE.values()] if obj is not None else [])
        default = choices[:6]
        picked = st.multiselect("3~8개", choices, default=default, max_selections=8, label_visibility="collapsed")

        st.markdown("#### 레시피")
        q = st.text_input("이름 검색", "chili", label_visibility="collapsed")

    hits = pool[pool["name"].fillna("").str.contains(q, case=False, regex=False)] \
        .sort_values("n_taste", ascending=False).head(60)
    if len(hits) == 0:
        with right:
            st.info("검색 결과가 없습니다. 다른 단어를 넣어보세요.")
        st.stop()
    with left:
        labels = [f"{n}" + ("" if t else "  (영양성분만)") for n, t in zip(hits["name"], hits["n_taste"])]
        sel = st.selectbox("레시피 선택", range(len(hits)), format_func=lambda i: labels[i],
                           label_visibility="collapsed")
    rid = int(hits.iloc[sel]["recipe_id"])
    rname = hits.iloc[sel]["name"]

    tol = {k: st.session_state.get(f"s_{k}", 0.0) + st.session_state.adj.get(k, 0.0) for k in AVAIL}
    orow = obj.set_index("recipe_id").loc[rid] if obj is not None and rid in set(obj["recipe_id"]) else None

    with right:
        st.markdown(f"#### {rname}")
        axes = []
        for lab in picked:
            kind, name = lab.split(" · ", 1)
            if kind == "맛":
                k = next(x for x in AVAIL if C.ko(x) == name)
                s = strengths[k].get(rid)
                if s is None:
                    axes.append((name, None, None, "리뷰 부족", False))
                else:
                    p = s - tol[k]
                    axes.append((name, min(max((s + 2) / 4, 0), 1), min(max((p + 2) / 4, 0), 1),
                                 f"나에게 {word_for(k, p)}", False))
            else:
                ok = next(x for x, v in C.OBJECTIVE.items() if v["ko"] == name)
                col = C.OBJECTIVE[ok]["column"]
                if orow is None or pd.isna(orow.get(col)):
                    axes.append((name, None, None, "정보 없음", True))
                else:
                    pct = float(orow[col + "_pct"])
                    val = f"{orow[col]:.0f} {C.OBJECTIVE[ok]['unit']} · 상위 {100 - pct * 100:.0f}%"
                    axes.append((name, pct, pct, val, True))

        if len(axes) >= 3:
            st.markdown('<div class="legend">'
                        '<span><i class="sw" style="border-top:2px dashed #7A7168"></i>레시피 자체</span>'
                        '<span><i class="sw" style="background:#B0301C;opacity:.35"></i>내 기준으로</span>'
                        '<span><i class="sw" style="background:#3F7F6B"></i>영양성분 (전체 레시피 중 위치)</span>'
                        '</div>', unsafe_allow_html=True)
            st.markdown(radar_svg(axes), unsafe_allow_html=True)
            st.caption("맛 축은 리뷰에서 추정한 강도(바깥일수록 강함), 영양 축은 전체 레시피 중 백분위(바깥일수록 많음)")
        else:
            st.info("육각형에 넣을 축을 3개 이상 고르세요.")

        if obj is not None:
            st.markdown(f'<div class="ncard"><div class="ntitle">영양성분</div>'
                        f'<div class="nsub">전체 {len(obj):,}개 레시피와 비교한 위치예요</div>'
                        f'{nut_tiles(orow)}</div>', unsafe_allow_html=True)

        rows_html = []
        for k in AVAIL:
            s = strengths[k].get(rid)
            if s is None:
                continue
            p = s - tol[k]
            rows_html.append(f'<div class="row"><div class="nm">{C.ko(k)}</div><div class="tr">'
                             f'<div class="tk" style="left:{pos(s)}%"></div><div class="dt" style="left:{pos(p)}%"></div>'
                             f'</div><div class="vl"><b>{word_for(k, p)}</b> · {p:+.2f}</div></div>')
        if rows_html:
            with st.expander("맛 축 자세히 · 가는 선은 레시피 자체, 동그란 점은 내 기준"):
                st.markdown("".join(rows_html), unsafe_allow_html=True)

        if labeled is not None and "review" in labeled.columns:
            ev = labeled[labeled["recipe_id"] == rid]
            if len(ev):
                with st.expander(f"근거가 된 리뷰 {len(ev)}건"):
                    for _, r in ev.head(6).iterrows():
                        tags = "".join(
                            f'<span class="chip" style="background:{"#B0301C" if r[k] > 0 else "#3F7F6B" if r[k] < 0 else "#D99A1F"}">'
                            f'{C.ko(k)} {float(r[k]):+.0f}</span>'
                            for k in AVAIL if k in r.index and pd.notna(r[k]))
                        st.markdown(f'<div class="quote">{tags}<br>{str(r["review"])[:220]}</div>',
                                    unsafe_allow_html=True)

        present = [k for k in AVAIL if strengths[k].get(rid) is not None]
        if present:
            st.markdown("###### 만들어 보셨다면, 축마다 실제로 어땠는지 골라주세요 (JAR 5점)")
            fbr = st.session_state.setdefault("fb_round", 0)
            picks = {}
            for k in present:
                p = strengths[k][rid] - tol[k]
                c1, c2 = st.columns([1, 3])
                c1.markdown(f"**{C.ko(k)}**  \n예상: {J.jar_label(p)}")
                picks[k] = (c2.radio(C.ko(k), J.JAR_VALUES, index=None, horizontal=True,
                                     format_func=lambda v: J.JAR_LABELS[v],
                                     key=f"jar_{fbr}_{rid}_{k}", label_visibility="collapsed"), p)
            if st.button("피드백 기록", disabled=all(v is None for v, _ in picks.values())):
                for k, (j, p) in picks.items():
                    if j is not None:
                        apply_feedback(k, j, p, rname)
                st.session_state.fb_round = fbr + 1
                save_profile(nick); st.rerun()
            memo = " · ".join(f"{C.ko(k)} {v:+.1f}" for k, v in st.session_state.adj.items() if v)
            if memo:
                saved = "저장됨" if safe_name(nick) else "닉네임을 넣으면 저장됩니다"
                st.markdown(f'<div class="memo">피드백으로 조정한 기준: {memo} · {saved}</div>',
                            unsafe_allow_html=True)


