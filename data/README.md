# data/

이 폴더에는 원본 데이터 두 파일을 직접 내려받아 넣어야 합니다.
(라이선스상 재배포가 허용되지 않아 저장소에는 포함하지 않았습니다.)

| 파일 | 내용 |
|---|---|
| `RAW_recipes.csv` | 레시피 231,637개 (재료, 조리 단계, 태그, 영양 정보) |
| `RAW_interactions.csv` | 리뷰 1,132,367건 (작성자, 레시피, 별점, 본문) |

## 다운로드

- 데이터셋: Food.com Recipes and User Interactions
- 주소: https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions
- 라이선스: Data files © Original Authors (Kaggle 표기)

```bash
# Kaggle API 사용 시 (저장소 최상위 폴더에서 실행)
pip install kaggle
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data --unzip
```

Kaggle 페이지에서 직접 받은 경우, 압축을 풀어 위 두 파일을 이 폴더에 넣으면 됩니다.
다른 파일(PP_*.csv, interactions_train.csv 등)은 사용하지 않습니다.

## 인용

B. P. Majumder, S. Li, J. Ni, J. McAuley, “Generating Personalized Recipes from Historical User Preferences,” EMNLP-IJCNLP, 2019.
