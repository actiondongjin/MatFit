# MatFit (맛핏)

**식이 제약을 고려한 개인 맞춤 레시피 추천: 리뷰 기반 재료 대체 효과 분석을 통한 맛 만족도 유지**

경희대학교 소프트웨어융합학과 · 2026-2 데이터분석캡스톤디자인 (SWCON32100)
팀 맛핏 · 우새봄, 이동진 · 지도교수 이원희

<p align="center"><img src="docs/images/web_main.png" width="720" alt="맛핏 메인 화면"></p>

---

## 1. 개요

저염·저당·다이어트처럼 식이 제약이 있는 사용자가 **먹고 싶은 레시피를 포기하지 않으면서 영양 기준을 지키도록** 돕는 레시피 추천 서비스입니다.

Food.com 리뷰에는 "소금을 반만 넣었더니 딱 좋았다", "설탕을 줄였는데도 여전히 달았다"처럼 레시피를 바꾼 경험과 그 결과가 함께 남아 있습니다. 맛핏은 이 리뷰를 분석하여 다음 세 가지를 제공합니다.

1. **식이 제약 필터 + 개인화 추천**: 한 끼 권장량을 넘는 레시피를 거르고, Word2Vec 재료·행동 벡터로 만든 취향 유사도와 인기도로 순위를 매깁니다.
2. **맛 변화 예측**: 소금·설탕·지방을 줄였을 때 맛이 부족 / 딱 적당 / 과함 중 어디로 변할지 랜덤 포레스트로 예측하고, SHAP으로 근거가 되는 재료를 보여 줍니다.
3. **대체 재료 제안**: 리뷰 속 "A 대신 B" 사례의 성공률을 윌슨 신뢰구간 하한으로 순위화하여, 근거가 충분한 대체 재료만 제안합니다.

<p align="center"><img src="docs/images/fig_system.png" width="720" alt="시스템 구성"></p>

## 2. 주요 결과

| 항목 | 결과 |
|---|---|
| 개인화 추천 Hit@10 (무작위 오답 / 인기 오답) | **0.631 / 0.204** (인기순 0.622 / 0.162, 무작위 0.096 / 0.099) · 가중치 선택에 쓰지 않은 사용자 2,500명 기준 인기 오답 시험에서 인기순 대비 +0.044 (95% CI +0.032 ~ +0.057) |
| 맛 변화 예측 모델 선정 | 분류 모델 6종 비교 → 랜덤 포레스트 (macro-F1 평균 1위 0.385, ECE 평균 0.035로 확률 오차 최소) |
| 맛 변화 예측 macro-F1 (최종, 입력 36개) | **0.422** (소금 0.448 · 설탕 0.410 · 지방 0.409, 무작위 0.333) |
| 기대효과 (같은 메뉴 20개, 인기순 대비 한 끼 평균) | 나트륨 677 → 79mg, 당류 23 → 7g, 평균 별점 차이 0.05 이내 |

단계별 상세 결과는 `out/*.txt`에 있습니다.

## 3. 데이터셋

### 원본 데이터 (Raw)

| 항목 | 내용 |
|---|---|
| 이름 | Food.com Recipes and User Interactions |
| 출처 | Kaggle · https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions |
| 수집 | Majumder et al. (EMNLP 2019) 연구팀이 Food.com에서 수집 |
| 규모 | `RAW_recipes.csv` 레시피 231,637개 · `RAW_interactions.csv` 리뷰 1,132,367건 (2000~2018) |
| 라이선스 | **Data files © Original Authors** (Kaggle 표기) |

라이선스가 재배포를 허용하지 않으므로 **원본 데이터는 이 저장소에 포함하지 않습니다.** 코드를 실행하기 전에 위 Kaggle 페이지에서 직접 내려받아 `data/` 폴더에 넣어 주세요. (같은 안내가 [`data/README.md`](data/README.md)에도 있습니다.)

```bash
# 방법 1: Kaggle 웹페이지에서 다운로드 후 압축 해제
# 방법 2: Kaggle API
pip install kaggle
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data --unzip
```

```
data/
├── RAW_recipes.csv
└── RAW_interactions.csv
```

데이터를 사용할 때는 데이터 제공 측이 요청한 다음 논문을 인용해 주세요.

```bibtex
@inproceedings{majumder2019generating,
  title     = {Generating Personalized Recipes from Historical User Preferences},
  author    = {Majumder, Bodhisattwa Prasad and Li, Shuyang and Ni, Jianmo and McAuley, Julian},
  booktitle = {Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP)},
  pages     = {5976--5982},
  year      = {2019}
}
```

### 전처리 데이터 (Preprocessed)

전처리 결과는 모두 `out/`에 생성됩니다. 원본 리뷰 문장이 들어 있거나 용량이 큰 파일(`reviews.csv` 328MB, `labeled_rule.csv` 339MB, `recipe_vecs.npz` 116MB 등)은 위 라이선스와 GitHub 용량 제한(100MB) 때문에 올리지 않았으며, 아래 [5. 전체 분석 파이프라인](#5-전체-분석-파이프라인)의 스크립트로 똑같이 다시 만들 수 있습니다.

저장소에는 원문이 없는 결과만 포함했습니다.

| 파일 | 내용 |
|---|---|
| `out/*.txt` | 각 단계의 결과 요약 (수치 · 표) |
| `out/fig_*.png` | 결과 그림 |
| `out/substitute_pairs.csv` | 대체 재료 쌍별 성공률 (웹 서비스가 사용) |
| `out/effect.csv` | 기대효과 계산 결과 |
| `out/penalty.csv` | JAR 페널티 분석 결과 |
| `out/w2v_eval.csv` | 추천 평가 결과 |
| `out/taste_models_summary.csv`, `out/taste_final_eval.csv` | 맛 변화 예측 모델 평가 결과 |

## 4. 설치

Python 3.10 이상을 권장합니다.

```bash
git clone https://github.com/actiondongjin/MatFit.git
cd MatFit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **모든 명령은 저장소 최상위 폴더(이 README가 있는 곳)에서 실행합니다.** 스크립트가 `data/`와 `out/`을 상대 경로로 읽고 씁니다.

### API 키 (선택)

LLM 라벨링(`02_label.py --mode llm`, `08_teacher.py`)과 AI 도우미(`ai_helper.py`)에만 OpenAI API 키가 필요합니다. 사용하려면 `.env.example`을 복사해 `.env`를 만들고 키를 넣어 주세요.

```bash
cp .env.example .env    # Windows: copy .env.example .env   (.env는 커밋되지 않음)
```

키가 없어도 웹 서비스와 모든 분석은 규칙 기반으로 동작합니다. 키가 있으면 웹 화면에 레시피 한글 이름 · 소개 · 조리 단계 번역 · 음식 이미지가 추가됩니다.

## 5. 실행 방법

### 5.1 빠른 시작: 웹 서비스 실행

원본 데이터를 `data/`에 넣은 뒤([3. 데이터셋](#3-데이터셋)), 웹 서비스에 필요한 결과만 만들고 서버를 실행합니다.

```bash
python 01_filter.py              # 맛·식감·대체를 언급한 리뷰 추출   → out/reviews.csv, out/stats.txt
python 02_label.py --mode rule   # JAR 척도 맛 라벨링                → out/labeled_rule.csv
python 13_w2v_recommend.py       # Word2Vec 벡터 학습 · 추천 평가 (약 5분) → out/recipe_vecs.npz
python 14_taste_change.py        # 맛 변화 예측 (약 1분)              → out/taste_change_risk.csv, out/tc_data_*.npz
python 15_substitute.py          # 대체 재료 성공률                   → out/substitute_pairs.csv

python web_server.py             # 데이터 로딩(30초~1분) 후 브라우저에서 http://localhost:8000 이 열림
python web_server.py --port 8100 --no-browser   # 포트 변경 · 브라우저 자동 실행 끔
```

- 위 다섯 단계는 이 순서대로 실행합니다. 14단계는 13단계의 `recipe_vecs.npz`로 재료 벡터 특징을, 15단계는 13단계의 재료 Word2Vec 모델로 대체 후보를 만들기 때문에 13단계 다음에 실행해야 보고서와 같은 결과가 나옵니다.
- 웹 서버는 `recipe_vecs.npz`가 없으면 실행되지 않습니다. `taste_change_risk.csv`와 `substitute_pairs.csv`가 없으면 각각 ‘바꿔서 만들기’ 예측과 대체 제안만 빠지고 나머지는 동작합니다.
- 웹 서버는 파이썬 표준 라이브러리 HTTP 서버와 `web/index.html` 한 장으로 동작하며, 추가 웹 프레임워크가 필요 없습니다.
- 메모리가 부족하면 `python 02_label.py --mode rule --workers 2 --chunk 10000`처럼 코어 수와 청크 크기를 줄이세요.

### 5.2 전체 분석 재현

보고서의 모든 결과를 다시 만들려면 아래 순서로 실행합니다. 5.1의 01 · 02 · 13 · 14 · 15를 먼저 실행한 뒤 이어서 실행하면 됩니다.

```bash
# 탐색적 분석
python 03_fit.py                 # 레시피 맛 강도 · 사용자 기준선 분리
python 04_diagnose.py            # 속성별 신호 진단 (ICC)
python 05_substitution.py        # 대체 쌍별 성공률
python 06_sub_rating.py          # 별점으로 본 대체 효과
python 11_penalty.py             # JAR 페널티 분석
python 12_target_check.py        # 저염식 가설 H1~H5 검증

# 추천 실험 (13 이후)
python 16_experiments.py         # 베이스라인(인기·별점·ItemKNN·PureSVD) 비교, 전체 순위 평가 (약 25분)
python 17_experiments2.py        # λ · 혼합 비율 조정(조정용 절반), 보고용 절반 검증, 맛 만족도 보정 (약 10분)
python 18_experiments3.py        # 식이 제약 언급 사용자에게 맛 정보가 중요한지 검증 (약 10분)
python 19_effect.py              # 기대효과 (인기순 대비 감소율)

# 맛 변화 예측 실험 (14 이후)
python 21_taste_tune.py          # 하이퍼파라미터 튜닝 · 순서형 로지스틱 계수
python 22_taste_models.py        # 분류 모델 6종 비교
python 23_taste_shap.py          # SHAP 해석 (21 · 22 결과 사용)
python 24_taste_extra.py         # 판정 가중치 · 학습 곡선 · 특징 묶음 제거 (22 결과 사용)
python 25_taste_final.py         # X·y 재정의, 감량 방법 · 작성자 입맛 특징 (약 7분)
python 26_outcome_words.py       # 정답 단어 빈도
python 27_taste_text.py          # 리뷰 글 TF-IDF 특징
python 28_taste_best.py          # 최종 모델 (입력 36개) (약 6분)
python 29_taste_check.py         # 작성자 입맛 · 감량 방법별 통계 검정
```

빠르게 동작만 확인하려면 일부 데이터로 실행할 수 있습니다: `01_filter.py --nrows 50000`, `13_w2v_recommend.py --nrows 50000`, `21`·`22`·`24`·`28` 단계의 `--quick`. 이때 수치는 보고서와 달라집니다.

괄호 안 시간은 결과 파일에 기록된 실행 시간이며, 컴퓨터 사양에 따라 달라집니다.

### 5.3 사람 정답으로 라벨링 비교 (선택, API 키 필요)

라벨링 방법 비교(규칙 · LLM zero-shot · LLM few-shot)는 사람이 직접 채점한 정답이 필요합니다. 채점 시트에는 리뷰 원문이 들어 있어 저장소에 포함하지 않았으므로, 재현하려면 다시 채점해야 합니다.

```bash
python 07_gold.py make --n 300                       # 채점 시트 out/gold_A.csv, out/gold_B.csv 생성
#   → 두 사람이 jar_grader.html(브라우저에서 열기)로 각자 채점
python 08_teacher.py --ids-from out/gold_A.csv --out out/teacher_gold.csv                  # zero-shot
python 08_teacher.py --ids-from out/gold_A.csv --fewshot 10 --out out/teacher_gold_fs10.csv # few-shot
python 07_gold.py score                              # 일치도 · 정확도 비교 → out/compare.txt
```

### 5.4 스크립트별 역할

번호가 빠진 단계(09, 10, 20)는 중간에 폐기한 실험입니다.

| 단계 | 스크립트 | 하는 일 | 주요 출력 (`out/`) |
|---|---|---|---|
| 전처리 | `01_filter.py` | 속성을 언급한 리뷰 추출, 레시피 메타데이터 정리 | `reviews.csv`, `stats.txt` |
| | `02_label.py --mode rule` | 10개 맛·식감 축을 JAR −2~+2로 라벨링 (`--mode llm` 선택) | `labeled_rule.csv` |
| 탐색 | `03_fit.py` | 레시피 강도와 사용자 기준선 분리 | `strength_*.csv`, `fig_validation.png` |
| | `04_diagnose.py` | 속성별 신호 진단 (ICC) | `diagnose.txt`, `fig_icc.png` |
| | `05_substitution.py` | 대체 쌍별 성공률 · 리뷰어 낙관 편향 | `substitution_pairs.csv` |
| | `06_sub_rating.py` | 별점으로 본 대체 효과 (선택 편향 보정) | `sub_rating.txt` |
| | `07_gold.py`, `08_teacher.py` | 사람 정답으로 규칙 · LLM 라벨링 비교 (5.3) | `compare.txt` |
| | `11_penalty.py` | JAR 페널티 분석 (맛 불만별 별점 감점) | `penalty.txt`, `fig_penalty.png` |
| | `12_target_check.py` | 식이 제약별 공급 · 수요 · 문제 · 해결 가설 검증 | `target_check.txt`, `target_by_decile.csv` |
| 추천 | `13_w2v_recommend.py` | Word2Vec 재료 벡터 + Item2Vec 행동 벡터, Hit@10 평가 | `recipe_vecs.npz`, `w2v_eval.txt` |
| 예측 | `14_taste_change.py` | 감량 리뷰 추출, 맛 변화 예측 데이터 생성 | `tc_data_*.npz`, `taste_change_risk.csv` |
| 대체 | `15_substitute.py` | 대체 재료 추천 (윌슨 하한 + 재료 벡터) | `substitute_pairs.csv`, `substitutes.txt` |
| 추천 실험 | `16`·`17`·`18_experiments*.py` | 베이스라인 비교, 인기도 결합(λ) 조정, 맛 정보의 효과 검증 | `experiments*.txt`, `taste_smoothed.csv` |
| 기대효과 | `19_effect.py` | 같은 메뉴에서 인기순 대비 나트륨 · 당류 · 칼로리 감소 | `effect.txt`, `effect.csv` |
| 예측 실험 | `21_taste_tune.py` | 하이퍼파라미터 튜닝, 순서형 로지스틱 계수 해석 | `taste_tune.txt` |
| | `22_taste_models.py` | 분류 모델 6종 비교 → 랜덤 포레스트 선정 | `taste_models.txt`, `fig_taste_models.png` |
| | `23_taste_shap.py` | SHAP 해석 | `taste_shap.txt`, `fig_shap_*.png` |
| | `24_taste_extra.py` | 판정 가중치, 학습 곡선, 특징 묶음 제거 실험 | `taste_extra.txt` |
| | `25_taste_final.py` | X·y 재정의, 감량 방법 · 작성자 입맛 특징 추가 | `taste_final.txt` |
| | `26_outcome_words.py` | 정답 단어 빈도 분석 | `outcome_words.txt` |
| | `27_taste_text.py` | 리뷰 글 TF-IDF 특징 | `taste_text.txt` |
| | `28_taste_best.py` | 최종 모델 (입력 36개, macro-F1 0.422) | `taste_best.txt` |
| | `29_taste_check.py` | 작성자 입맛 · 감량 방법별 결과 통계 검정 | `taste_check.txt` |

공통 모듈: `config.py`(속성 정의), `jar.py`(JAR 척도), `ing_canon.py`(재료 이름 통일), `ai_helper.py`(선택 AI 기능)

### 5.5 주요 결과가 기록된 파일

| 결과 | 파일 |
|---|---|
| 추천 Hit@10 · NDCG@10 (평가 사용자 5,000명) | `out/w2v_eval.txt` |
| 보고용 2,500명 유의성 검정, PureSVD 비교 | `out/experiments2.txt`, `out/experiments.txt` |
| JAR 페널티 (싱겁다 감점 1.28점 등) | `out/penalty.txt` |
| 저염식 가설 검증, 나트륨 10분위 | `out/target_check.txt` |
| 라벨링 방법 비교 (가중 κ) | `out/compare.txt` |
| 분류 모델 6종 비교, ECE | `out/taste_models.txt` |
| 최종 모델 macro-F1 0.422, 클래스별 F1 | `out/taste_best.txt` |
| SHAP 해석 | `out/taste_shap.txt`, `out/fig_shap_*.png` |
| 감량 방법 · 작성자 입맛별 결과 | `out/taste_check.txt`, `out/taste_final.txt` |
| 대체 재료 순위 | `out/substitutes.txt` |
| 기대효과 (나트륨 677 → 79mg 등) | `out/effect.txt` |

### 5.6 이전 데모 (참고)

최종 서비스는 `web_server.py`이며, 아래는 개발 중 사용한 Streamlit 데모입니다.

```bash
python -m streamlit run app.py        # 분석 결과 대시보드 (03~06, 11 결과 사용)
python -m streamlit run demo_app.py   # 이전 추천 데모 (13 · 14 · 15 결과, 17 결과가 있으면 사용)
```

## 6. 사용 설명서 (웹 서비스)

1. **식단 목표 선택**: 메인 화면의 저염 · 저당 · 다이어트 카드를 누르면 한 끼 권장량 상한(나트륨 140mg, 당류 17g, 667kcal)이 자동으로 설정됩니다. 여러 개를 함께 고를 수 있고, 슬라이더로 상한을 바꿀 수 있습니다.
2. **조건 선택**: 피할 재료(주요 알레르기 9종 + 직접 입력), 가진 재료, 조리 시간, 카테고리를 칩으로 고릅니다. 정렬은 ‘인기’와 ‘내 입맛 위주’ 중에서 선택합니다.
3. **기대효과 확인**: 화면 아래에 같은 조건에서 그냥 고를 때(인기순)와 비교한 나트륨 · 당류 · 칼로리 감소율이 표시됩니다.
4. **추천 카드 보기**: 각 카드에 영양값, ‘너무 짜다’ 같은 실제 맛 리뷰 수, 추천 이유 한 줄이 표시됩니다. 마음에 드는 레시피는 찜할 수 있습니다.
5. **레시피 상세**
   - **맛 정보**: ‘딱 좋다’, ‘너무 짜다’ 등 반응별 리뷰 수와 실제 리뷰 문장
   - **바꿔서 만들기**: 소금 · 설탕 · 지방을 줄였을 때의 결과를 “10명 중 6명은 딱 적당”처럼 표시하고, 근거 재료와 대체 재료를 함께 제시
   - **재료 · 만드는 법**
6. **기록**: 찜하거나 요리한 기록은 다음 추천의 취향 벡터에 반영됩니다.

<p align="center">
  <img src="docs/images/web_detail.png" width="420" alt="레시피 상세 화면">
  <img src="docs/images/web_cards.png" width="420" alt="추천 카드">
</p>

## 7. 폴더 구조

```
MatFit/
├── data/                 # 원본 데이터 (직접 다운로드, data/README.md 참고)
├── out/                  # 실행 결과 (요약 · 그림만 커밋)
├── web/index.html        # 웹 서비스 화면
├── docs/images/          # README 이미지
├── 01_filter.py … 29_taste_check.py
├── web_server.py         # 웹 서비스 서버
├── config.py, jar.py, ing_canon.py, ai_helper.py
├── app.py, demo_app.py   # 이전 Streamlit 데모
├── requirements.txt
└── .env.example
```

## 8. 참고문헌

- B. P. Majumder, S. Li, J. Ni, J. McAuley, “Generating Personalized Recipes from Historical User Preferences,” EMNLP-IJCNLP, 2019.
- C. Trattner, D. Elsweiler, “Food Recommender Systems: Important Contributions, Challenges and Future Research Directions,” arXiv:1711.02760, 2017.
- M. Ge, F. Ricci, D. Massimo, “Health-aware Food Recommender System,” RecSys, 2015.
- C.-Y. Teng, Y.-R. Lin, L. A. Adamic, “Recipe Recommendation Using Ingredient Networks,” WebSci, 2012.
- T. Mikolov et al., “Efficient Estimation of Word Representations in Vector Space,” arXiv:1301.3781, 2013.
- O. Barkan, N. Koenigstein, “Item2Vec: Neural Item Embedding for Collaborative Filtering,” IEEE MLSP, 2016.
- L. Breiman, “Random Forests,” Machine Learning, 45, 2001.
- S. M. Lundberg, S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” NeurIPS, 2017.

## 9. 라이선스

- **코드**: 이 저장소의 소스 코드는 교육 목적으로 공개합니다. (라이선스를 정한 뒤 `LICENSE` 파일을 추가하세요.)
- **데이터**: Food.com 데이터의 권리는 원저작자에게 있으며(Kaggle 표기: *Data files © Original Authors*), 이 저장소는 원본 데이터를 재배포하지 않습니다.