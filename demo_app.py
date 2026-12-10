"""
웹 데모 v2 · 식이 제약 맞춤 레시피 추천

  ① 한 줄로 말하기   "당뇨가 있어서 단 걸 줄여야 해요. 간식으로 머핀" → AI 가 조건으로 정리
  ② 입맛 알려주기     좋아하는 요리 몇 개만 고르면 Word2Vec 취향 벡터가 만들어짐 (선택)
  ③ 추천 보드         AI 사진 · 한글 이름 · 한 줄 요약 · 추천 이유 · 영양 배지
  ④ 기대효과          그냥 고를 때(같은 메뉴 인기순)보다 한 끼에 얼마나 줄어드는지 + 맛 평가 유지
  ⑤ 상세 보기         재료 · 만드는 법(한국어) · 영양 · 맛 정보 · 바꿔서 만들기 · 별점 기록

먼저 필요한 것 (한 번만):
  python 13_w2v_recommend.py            → out/recipe_vecs.npz
  python 14_taste_change.py             → out/taste_change_risk.csv   (없으면 '바꿔도 맛 괜찮을 확률' 없음)
  python 15_substitute.py               → out/substitute_pairs.csv    (없으면 대체 제안 없음)
  python 17_experiments2.py             → out/taste_smoothed.csv      (없으면 자기 리뷰만으로 맛 표시)
AI 기능 (선택): .env 에 OPENAI_API_KEY=...  → 조건 해석 · 한글 소개 · 단계 번역 · 사진 생성
                없으면 규칙 해석 · 영어 이름 · 아이콘으로 그대로 동작

실행:
  python -m streamlit run demo_app.py
"""

import ast
import importlib.util
import os
import re

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

import ai_helper as AI  # noqa: E402  (chdir 뒤에 불러야 .env · out/ 경로가 맞음)

st.set_page_config(page_title="식이 제약 맞춤 레시피 추천", page_icon="🥗", layout="wide")


def _import13():
    spec = importlib.util.spec_from_file_location("rec13", os.path.join(HERE, "13_w2v_recommend.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _import13()

DIET_KEY = {"저염": "sodium_mg", "저당": "sugar_g", "다이어트": "kcal"}
DIET_INFO = {   # 사용자에게 보여줄 말 (숫자를 몰라도 되게)
    "저염": ("🧂", "나트륨", "mg", "고혈압·신장 관리", "FDA 저나트륨 기준 (1인분 140mg 이하)", M.SODIUM_DV_MG),
    "저당": ("🍬", "당류", "g", "당뇨·혈당 관리", "WHO 하루 50g ÷ 3끼 (1인분 17g 이하)", M.SUGAR_DV_G),
    "다이어트": ("🔥", "칼로리", "kcal", "체중 관리", "하루 2,000kcal ÷ 3끼 (1인분 667kcal 이하)", 2000),
}
COL = {"sodium_mg": "sodium_mg", "sugar_g": "sugar_g", "kcal": "calories"}
TAGS = ["전체", "디저트", "메인", "아침", "빵", "샐러드", "수프", "간식", "반찬"]
EXAMPLES = [
    ("🩺 당뇨 · 간식", "당뇨가 있어서 단 걸 줄여야 해요. 간식으로 머핀 먹고 싶어요"),
    ("❤️ 고혈압 · 저녁", "고혈압이라 싱겁게 먹어야 해요. 저녁으로 치킨 요리 추천해 주세요"),
    ("🏃 다이어트 · 알레르기", "다이어트 중이고 땅콩 알레르기가 있어요. 디저트로 케이크"),
]
LAM = {"검증된 인기 레시피 위주": 1.0, "내 입맛 위주": 0.25}


# ── 데이터 · 모델 (처음 한 번) ─────────────────────────────────
@st.cache_resource(show_spinner="레시피 23만 개와 Word2Vec 벡터를 불러오는 중… (처음 한 번만, 30초 안팎)")
def load_all():
    if not os.path.exists("out/recipe_vecs.npz"):
        return None
    M.USE_SMOOTHED[0] = True
    rec, rv = M.load(None)
    z = np.load("out/recipe_vecs.npz")
    rec = rec.set_index("id").loc[z["ids"]].reset_index()
    rec = M.recipe_stats(rec, rv)
    R = M.Recommender(rec, z["ingr"], z["item"], z["has_item"], 0.5)
    info = pd.read_csv("data/RAW_recipes.csv",
                       usecols=["id", "minutes", "n_steps", "steps", "description", "ingredients", "n_ingredients"]
                       ).set_index("id")
    risk = pd.read_csv("out/taste_change_risk.csv") if os.path.exists("out/taste_change_risk.csv") else None
    subs = None
    if os.path.exists("out/substitute_pairs.csv"):
        sp = pd.read_csv("out/substitute_pairs.csv")
        subs = sp[(sp["사례수"] >= 5) & (sp["성공률"] >= 0.8)].sort_values("신뢰하한", ascending=False)
    hist = rv[["user_id", "recipe_id", "rating", "date"]].copy()
    # 입맛 고르기용: 종류별 인기 레시피
    pool = []
    for t in ["desserts", "main-dish", "breakfast", "salads", "soups-stews", "breads", "side-dishes", "snacks"]:
        sub = rec[rec["tags"].str.contains(f"'{t}'", regex=False) & ~rec["id"].isin(pool)]
        pool += sub.nlargest(2, "n_reviews")["id"].tolist()
    return dict(R=R, rec=rec, info=info, risk=risk, subs=subs, hist=hist, pool=pool[:12],
                names=rec.set_index("id")["name"])


D = load_all()
if D is None:
    st.error("out/recipe_vecs.npz 가 없습니다. 먼저 `python 13_w2v_recommend.py` 를 한 번 돌려 주세요.")
    st.stop()
R, rec, info, names = D["R"], D["rec"], D["info"], D["names"]
ALLERGEN_KEYS = list(M.ALLERGENS)

ss = st.session_state
ss.setdefault("history", [])     # [(recipe_id, rating)]
ss.setdefault("cond", None)      # 해석된 조건
ss.setdefault("ask", "")


def row(rid):
    return rec.iloc[int(R.idx[rid])]


def ing_list(rid):
    try:
        return ast.literal_eval(info.at[rid, "ingredients"])
    except Exception:
        return []


def desc(rid):
    if rid not in info.index:
        return ""
    v = info.at[rid, "description"]
    return "" if pd.isna(v) else str(v)[:300]


def food_url(rid):
    slug = re.sub(r"[^a-z0-9]+", "-", str(names.get(rid, "")).lower()).strip("-")
    return f"https://www.food.com/recipe/{slug}-{rid}"


def picture(rid, height=180):
    p = AI.image_path(rid)
    if p:
        st.image(p, use_container_width=True, caption="AI 생성 이미지 (실제 사진 아님)")
    else:
        st.markdown(f"<div style='height:{height}px;border-radius:12px;background:linear-gradient(135deg,#F4EBDD,#E2ECE7);"
                    f"display:flex;align-items:center;justify-content:center;font-size:{height // 2}px'>"
                    f"{AI.emoji_for(names.get(rid, ''))}</div>", unsafe_allow_html=True)


def sub_hint(rid, diets, avoid):
    subs = D["subs"]
    if subs is None:
        return None
    have = {t.replace("_", " ") for t in R.rec["ing_list"].iat[int(R.idx[rid])]}
    for dk in ("sugar_g", "kcal", "sodium_mg"):
        if dk not in diets:
            continue
        for it in M.DIET_SUB_ITEMS[dk]:
            if it in have:
                c = subs[subs["sub_from"] == it]
                if avoid:
                    c = c[[not any(re.search(M.ALLERGENS.get(M.ALLERGEN_ALIAS.get(a, a), rf"\b{re.escape(a)}"), t, re.I)
                                   for a in avoid) for t in c["sub_to"]]]
                if len(c):
                    r0 = c.iloc[0]
                    return dict(frm=it, to=r0["sub_to"], p=float(r0["성공률"]), n=int(r0["사례수"]))
    return None


def add_history(rid, stars, msg=True):
    ss.history.append((int(rid), int(stars)))
    if msg:
        st.toast(f"기록에 추가: {names.get(rid, rid)} {'★' * int(stars)} → 다음 추천에 반영")


# ── 왼쪽: 추천 성향 · 내 기록 ────────────────────────────────
with st.sidebar:
    st.header("추천 성향")
    mode = st.radio("어떤 레시피를 먼저 볼까요?", list(LAM), index=0,
                    help="검증된 인기 레시피 위주 = 평가에서 정확도가 가장 높았던 설정(λ 1.0) · "
                         "내 입맛 위주 = 유명 레시피끼리 겨룬 시험에서 가장 높았던 설정(λ 0.25)")
    lam = LAM[mode]

    st.header("내 요리 기록")
    H = ss.history
    if H:
        st.caption(f"{len(H)}개 · 최근 6개")
        for rid, r in H[-6:][::-1]:
            st.markdown(f"{'★' * int(r)}{'☆' * (5 - int(r))} {names.get(rid, rid)}")
        if st.button("기록 비우기"):
            ss.history = []
            st.rerun()
    else:
        st.caption("아직 없어요. 아래 ‘입맛 알려주기’나 레시피 상세에서 별점을 남기면 쌓여요.")
    with st.expander("발표용: 예시 사용자 불러오기"):
        uid = st.number_input("사용자 ID", value=401320, step=1)
        if st.button("불러오기", use_container_width=True):
            h = D["hist"][D["hist"]["user_id"] == uid].sort_values("date")
            ss.history = list(zip(h["recipe_id"].astype(int), h["rating"].astype(int)))
            st.rerun()

    st.header("AI 기능")
    if AI.ai_on():
        st.success(f"켜짐 · {AI.TEXT_MODEL}")
        make_img = st.toggle("추천 사진 AI로 만들기", value=False,
                             help=f"{AI.IMAGE_MODEL} 로 레시피마다 한 장 생성 (한 번 만든 사진은 저장해서 재사용). 장당 비용이 듭니다.")
    else:
        st.info("꺼짐 (.env 에 OPENAI_API_KEY 없음) · 규칙 해석과 아이콘으로 동작해요")
        make_img = False
    for k, v in AI.LAST_ERROR.items():
        if v:
            st.caption(f"⚠️ 최근 {k} 오류: {v}")


# ── ① 한 줄로 말하기 ────────────────────────────────────────
st.title("🥗 오늘 뭐 먹지?")
st.markdown("**건강 상황과 먹고 싶은 걸 편하게 말해 주세요.** AI가 식단 조건으로 정리하고, "
            "리뷰 113만 건을 바탕으로 **맛은 지키면서** 내 입맛에 맞는 레시피를 골라 드려요.")

with st.form("ask_form", border=False):
    c1, c2 = st.columns([6, 1])
    text = c1.text_input("요청", value=ss.ask, label_visibility="collapsed",
                         placeholder="예: 당뇨가 있어서 단 걸 줄여야 해요. 간식으로 머핀 먹고 싶어요")
    go = c2.form_submit_button("추천받기", type="primary", use_container_width=True)
ex_cols = st.columns(len(EXAMPLES))
for col, (lab, ex) in zip(ex_cols, EXAMPLES):
    if col.button(lab, use_container_width=True):
        text, go = ex, True
        ss.ask = ex

if go and text.strip():
    ss.ask = text
    with st.spinner("AI가 요청을 이해하는 중…" if AI.ai_on() else "요청을 정리하는 중…"):
        ss.cond = AI.parse_request(text, ALLERGEN_KEYS, TAGS)

cond = ss.cond
if cond is None:
    st.info("위 예시 버튼을 눌러 바로 체험해 보세요.")
    st.stop()

# ── 이해한 조건 (고칠 수 있게) ─────────────────────────────────
diets = {DIET_KEY[d] for d in cond["diets"]}
limits = {DIET_KEY[d]: cond["limits"].get(DIET_KEY[d], M.MEAL_DEFAULT[DIET_KEY[d]]) for d in cond["diets"]}
avoid = cond["allergens"] + cond["avoid"]

with st.container(border=True):
    st.markdown(f"**{'🤖 AI가' if cond['source'] == 'AI' else '📝'} 이렇게 이해했어요** — {cond['summary']}")
    chips = []
    for d in cond["diets"]:
        ic, nm, unit, who, why, _ = DIET_INFO[d]
        chips.append(f"{ic} **{d}** ({who}) · {nm} {limits[DIET_KEY[d]]:g}{unit} 이하")
    if avoid:
        chips.append("🚫 " + ", ".join(avoid) + " 제외")
    chips.append(f"🔎 {cond['query'] or '모든 메뉴'}" + (f" · {cond['tag']}" if cond["tag"] != "전체" else ""))
    st.markdown("　".join(chips))
    st.caption("기준은 한 끼 권장량으로 자동 설정돼요. 숫자를 몰라도 괜찮아요.")
    with st.expander("조건 직접 고치기"):
        a, b = st.columns(2)
        nd = a.multiselect("식이 제약", list(DIET_KEY), default=cond["diets"])
        na = b.multiselect("알레르기", ALLERGEN_KEYS, default=cond["allergens"])
        nq = a.text_input("메뉴 (영어)", value=cond["query"])
        nt = b.selectbox("요리 종류", TAGS, index=TAGS.index(cond["tag"]))
        nl = {}
        cols = st.columns(3)
        for i, d in enumerate(nd):
            ic, nm, unit, who, why, _ = DIET_INFO[d]
            nl[DIET_KEY[d]] = cols[i].number_input(f"{nm} 상한 ({unit})", value=float(limits.get(DIET_KEY[d], M.MEAL_DEFAULT[DIET_KEY[d]])),
                                                   help=f"기본값: {why}. 더 엄격하게 하고 싶을 때만 바꾸세요.")
        if st.button("이 조건으로 다시 찾기"):
            ss.cond = {**cond, "diets": nd, "allergens": na, "query": nq.strip().lower(), "tag": nt,
                       "limits": nl, "summary": AI._rule_summary({**cond, "diets": nd, "allergens": na, "query": nq})}
            st.rerun()

# ── ② 입맛 알려주기 (기록 없을 때) ──────────────────────────────
if not ss.history:
    with st.expander("👅 입맛을 알려 주면 더 잘 맞춰요 (선택) — 좋아하는 요리를 골라 주세요", expanded=False):
        pool = D["pool"]
        pd_ = AI.describe([{"id": int(r_), "name": names[r_], "description": desc(r_), "ingredients": ing_list(r_)} for r_ in pool])
        cols = st.columns(4)
        for i, r_ in enumerate(pool):
            with cols[i % 4]:
                picture(r_, 110)
                st.markdown(f"**{pd_[r_]['ko_name']}**")
                if st.button("좋아요 ♥", key=f"like{r_}", use_container_width=True):
                    add_history(r_, 5)
                    st.rerun()

# ── 추천 ─────────────────────────────────────────────────────
M.FINAL_CFG["lam"] = lam
filt = dict(query=cond["query"] or None, sodium_max=limits.get("sodium_mg"), kcal_max=limits.get("kcal"),
            sugar_max=limits.get("sugar_g"), avoid=avoid, tag=None if cond["tag"] == "전체" else cond["tag"])
notice = None
if (R.pop[R.candidates(**filt)] >= 3).sum() == 0 and filt["tag"]:
    filt["tag"] = None
    notice = f"‘{cond['tag']}’ 종류에는 맞는 레시피가 없어 종류 제한 없이 찾았어요."
if (R.pop[R.candidates(**filt)] >= 3).sum() == 0 and filt["query"]:
    notice = f"‘{filt['query']}’ 중에는 조건에 맞는 레시피가 없어 모든 메뉴에서 찾았어요."
    filt["query"] = None
axes = [a for k in ("sodium_mg", "sugar_g", "kcal") if k in diets for a in M.DIET_AXES[k]] or None
mod = next((M.DIET_MOD[k] for k in ("sugar_g", "kcal", "sodium_mg") if k in diets), None)
risk = None
if mod and D["risk"] is not None:
    rk = D["risk"]
    risk = rk[rk["바꾼 것"] == mod].set_index("recipe_id")
tv = R.taste(axes)
t_avg = float(np.nanmean(tv[R.pop >= 3]))

K = 9
res = R.recommend(ss.history, k=K, min_reviews=3, axes=axes, **filt)
if res.empty:
    st.warning("조건을 만족하는 레시피가 없어요. ‘조건 직접 고치기’에서 기준을 조금 완화해 보세요.")
    st.stop()
if notice:
    st.info(notice)

# ── ④ 기대효과 ──────────────────────────────────────────────
base_f = {**filt, "sodium_max": None, "kcal_max": None, "sugar_max": None}
bc = R.candidates(**base_f)
bc = bc[R.pop[bc] >= 3]
base = rec.iloc[bc[np.argsort(-R.pop[bc])[:K]]] if len(bc) else rec.iloc[[]]
st.subheader("이 추천을 따르면")
if diets and len(base):
    cols = st.columns(len(diets) + 1)
    for i, d in enumerate([d for d in cond["diets"]]):
        k = DIET_KEY[d]
        ic, nm, unit, who, why, dv = DIET_INFO[d]
        b_, r_ = float(base[COL[k]].mean()), float(res[COL[k]].mean())
        cut = (b_ - r_) / b_ * 100 if b_ > 0 else 0
        cols[i].metric(f"{ic} 한 끼 {nm}", f"{r_:,.0f}{unit}", f"{r_ - b_:+,.0f}{unit} ({-cut:+.0f}%)", delta_color="inverse")
        cols[i].caption(f"그냥 고를 때 {b_:,.0f}{unit} → 하루 권장량의 {b_ / dv * 100:.0f}% → **{r_ / dv * 100:.0f}%**  \n"
                        f"하루 세 끼면 약 **{(b_ - r_) * 3:,.0f}{unit}** 덜 먹어요")
    if t_avg > 0:
        bt = np.nanmean(tv[R.idx[base["id"]].to_numpy()]) / t_avg
        rt = np.nanmean(res["taste"].astype(float)) / t_avg
        cols[-1].metric("😋 맛이 적당했다는 평", f"평균의 {rt:.1f}배")
        cols[-1].caption(f"그냥 고를 때 평균의 {bt:.1f}배  \n" + "줄여도 맛 평가는 " + ("그대로 유지돼요" if rt >= bt - 0.05 else "조금 낮아져요 — 아래 ‘바꿔서 만들기’를 참고하세요"))
    st.caption(f"‘그냥 고를 때’ = 같은 메뉴를 조건 없이 인기순으로 고른 상위 {K}개 평균. 의학적 효과가 아니라 영양 섭취량 비교예요.")
elif not diets:
    st.caption("식이 제약을 말해 주면 그냥 고를 때보다 한 끼에 얼마나 줄어드는지 보여 드려요.")

# ── ③ 추천 보드 ─────────────────────────────────────────────
ids = res["id"].astype(int).tolist()
main_ax = (axes or ["salty"])[0]
facts = {}
for _, r in res.iterrows():
    rid = int(r["id"])
    f = []
    for d in cond["diets"]:
        k = DIET_KEY[d]
        ic, nm, unit, *_ = DIET_INFO[d]
        f.append(f"{nm} {r[COL[k]]:,.0f}{unit} (한 끼 기준 {limits[k]:g}{unit} 이하)")
    if pd.notna(r.taste) and t_avg > 0 and r.taste / t_avg >= 1.1:
        f.append(f"맛이 적당했다는 리뷰가 평균의 {r.taste / t_avg:.1f}배")
    if isinstance(r.get("because"), str):
        f.append(f"사용자가 좋아한 '{r['because']}'와 비슷함")
    f.append(f"별점 {r.rating_bayes:.1f} · 리뷰 {int(r.n_reviews)}건")
    facts[rid] = f

with st.spinner("AI가 레시피를 소개하는 중…" if AI.ai_on() else ""):
    intro = AI.describe([{"id": rid, "name": names[rid],
                          "description": desc(rid),
                          "ingredients": ing_list(rid), "minutes": int(info.at[rid, "minutes"]) if rid in info.index else None,
                          "n_ing": int(info.at[rid, "n_ingredients"]) if rid in info.index else None,
                          "facts": facts[rid]} for rid in ids],
                        context_key="|".join(sorted(cond["diets"])) + str(lam))
if make_img:
    with st.spinner("AI가 음식 사진을 만드는 중… (처음 한 번만, 레시피당 10초 안팎)"):
        AI.generate_images([(rid, names[rid], ing_list(rid)) for rid in ids])


def _rated(rid):
    v = ss.get(f"fbd{rid}")
    if v is not None:
        add_history(rid, v + 1)
        ss[f"fbd{rid}"] = None
        ss["_just_rated"] = rid


@st.dialog("레시피 자세히", width="large")
def detail(rid):
    r = row(rid)
    it = intro.get(rid) or AI.describe([{"id": rid, "name": names[rid], "facts": []}])[rid]
    a, b = st.columns([2, 3])
    with a:
        picture(rid, 220)
    with b:
        st.markdown(f"### {it['ko_name']}")
        st.caption(f"{names[rid]} · [Food.com 원문]({food_url(rid)})")
        if it["summary"]:
            st.markdown(it["summary"])
        if it.get("why"):
            st.markdown(f"💡 {it['why']}")
        m_ = int(info.at[rid, "minutes"]) if rid in info.index else None
        st.markdown(f"⏱ {m_}분 · 재료 {len(ing_list(rid))}가지 · ★ {r.rating_bayes:.1f} (리뷰 {int(r.n_reviews)}건)")
    t1, t2, t3, t4 = st.tabs(["재료", "만드는 법", "영양 · 맛", "바꿔서 만들기"])
    with t1:
        st.markdown("\n".join(f"- {x}" for x in ing_list(rid)))
    with t2:
        try:
            steps = ast.literal_eval(info.at[rid, "steps"])
        except Exception:
            steps = []
        ko = AI.translate_steps(rid, steps) if steps else None
        st.markdown("\n".join(f"{i + 1}. {s}" for i, s in enumerate(ko or steps)) or "단계 정보가 없어요.")
        if ko is None and steps:
            st.caption("AI 기능이 꺼져 있어 원문으로 보여요.")
    with t3:
        c = st.columns(3)
        c[0].metric("칼로리", f"{r.calories:.0f}kcal")
        c[1].metric("나트륨", f"{r.sodium_mg:.0f}mg")
        c[2].metric("당류", f"{r.sugar_g:.0f}g")
        for ax in (axes or list(M.TASTE_AXES)):
            ko_, lo_w, hi_w = M.TASTE_AXES[ax]
            v = R.taste([ax])[int(R.idx[rid])]
            av = np.nanmean(R.taste([ax])[R.pop >= 3])
            if pd.notna(v) and av > 0:
                st.markdown(f"**{ko_}** 딱 적당했다는 평 {v:.0%} (평균 {av:.0%}, **{v / av:.1f}배**)")
                lo, hi, n = r.get(f"low_{ax}"), r.get(f"high_{ax}"), r.get(f"n_{ax}", 0)
                if pd.notna(lo) and pd.notna(hi) and n and n >= 3:
                    st.caption(f"불만은 주로 ‘{hi_w if hi > lo else lo_w}’ 쪽 (리뷰 {int(n)}건)")
        st.caption("리뷰는 맛이 이상할 때 주로 맛을 언급해서 ‘딱 적당’ 비율 자체는 낮게 나와요. 평균과 비교해서 보세요.")
    with t4:
        p_ok = risk.at[rid, "p_적당"] if risk is not None and rid in risk.index else None
        if mod:
            st.markdown(f"**{mod.split()[0]}{'을' if mod.startswith('소금') else '을'} 줄여도 맛이 적당할 확률**: "
                        + (f"{p_ok:.0%}" if p_ok is not None else "관련 리뷰가 부족해 예측하지 않았어요"))
        h = sub_hint(rid, diets, avoid)
        if h:
            st.markdown(f"**대체 제안**: {h['frm']} → **{h['to']}** — 리뷰 {h['n']}건 중 {h['p']:.0%} 성공")
        if not mod and not h:
            st.caption("식이 제약을 고르면 줄이거나 바꿔서 만드는 방법을 알려 드려요.")
    st.divider()
    st.markdown("**요리해 보셨나요?** 별점을 남기면 다음 추천에 반영돼요.")
    st.feedback("stars", key=f"fbd{rid}", on_change=_rated, args=(rid,))
    if ss.get("_just_rated") == rid:
        ss["_just_rated"] = None
        st.rerun()


st.subheader(f"추천 레시피 {len(res)}개" + (" · 내 기록 반영" if ss.history else " · 인기순 (입맛을 알려 주면 맞춰 드려요)"))
cols = st.columns(3)
for i, (_, r) in enumerate(res.iterrows()):
    rid = int(r["id"])
    it = intro[rid]
    with cols[i % 3].container(border=True):
        picture(rid)
        st.markdown(f"**{i + 1}. {it['ko_name']}**")
        if it["ko_name"].lower() != names[rid].lower():
            st.caption(names[rid])
        if it["summary"]:
            st.markdown(it["summary"])
        badges = []
        for d in cond["diets"]:
            k = DIET_KEY[d]
            ic, nm, unit, *_ = DIET_INFO[d]
            badges.append(f"{ic} {nm} {r[COL[k]]:,.0f}{unit}")
        if rid in info.index:
            badges.append(f"⏱ {int(info.at[rid, 'minutes'])}분")
        badges.append(f"★ {r.rating_bayes:.1f} ({int(r.n_reviews)})")
        if pd.notna(r.taste) and t_avg > 0:
            badges.append(f"😋 맛 평 {r.taste / t_avg:.1f}배")
        st.caption(" · ".join(badges))
        if it.get("why"):
            st.markdown(f"<span style='color:#2E6352'>💡 {it['why']}</span>", unsafe_allow_html=True)
        if st.button("자세히 보기", key=f"open{rid}", use_container_width=True):
            detail(rid)

with st.expander(f"비교: 조건 없이 같은 메뉴를 인기순으로 고르면 (상위 5)"):
    for j, (_, b) in enumerate(base.head(5).iterrows()):
        vals = " · ".join(f"{DIET_INFO[d][1]} {b[COL[DIET_KEY[d]]]:,.0f}{DIET_INFO[d][2]}" for d in cond["diets"])
        st.markdown(f"{j + 1}. {b['name']} (리뷰 {int(b.n_reviews)})" + (f" — {vals}" if vals else ""))