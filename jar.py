"""
JAR(Just-About-Right) 척도 공통 정의

소비자 관능검사에서 쓰는 표준 5점 척도.
    -2 너무 약함 · -1 약간 약함 · 0 딱 좋음 · +1 약간 강함 · +2 너무 강함

우리 모델과의 관계
    JAR 응답 = 레시피 강도 − 그 사람이 원하는 강도(기준선)
    → 03_fit.py 의 분해식(관측 = 강도 − 기준선)이 JAR 응답 모델과 같은 구조다.

앱(app.py), 페널티 분석(11_penalty.py), 사람 채점·LLM 라벨링이 모두 이 정의를 쓴다.
"""

JAR_VALUES = [-2, -1, 0, 1, 2]
JAR_LABELS = {-2: "너무 약함", -1: "약간 약함", 0: "딱 좋음", 1: "약간 강함", 2: "너무 강함"}

# 페널티 분석에서 묶는 그룹
GROUPS = {"low": "부족(−2·−1)", "jar": "딱 좋음(0)", "high": "과함(+1·+2)"}

# 사람 채점·LLM 프롬프트에 그대로 쓰는 기준 문구
ANCHOR_GUIDE = """각 축을 리뷰어 본인이 느낀 정도로 JAR 5점 중 하나로 고른다.
  -2 너무 약함   (예: "전혀 안 매웠다", "너무 싱거웠다")
  -1 약간 약함   (예: "조금 더 달았으면 좋겠다", "간이 살짝 부족했다")
   0 딱 좋음     (예: "간이 딱 맞았다", "적당히 매웠다")
  +1 약간 강함   (예: "살짝 짰다", "조금 매운 편")
  +2 너무 강함   (예: "너무 매워서 못 먹었다", "엄청 달았다")
리뷰가 그 축을 언급하지 않으면 빈칸. 좋았는지 싫었는지가 아니라 '세기'를 고른다."""


def to_jar(p):
    """연속값(예: 레시피 강도 − 내 기준선)을 가장 가까운 JAR 정수로."""
    if p is None:
        return None
    return int(max(-2, min(2, round(float(p)))))


def jar_label(p):
    j = to_jar(p)
    return None if j is None else JAR_LABELS[j]


def group_of(v):
    """JAR 점수를 페널티 분석 그룹으로."""
    if v is None or v != v:
        return None
    return "low" if v < 0 else "high" if v > 0 else "jar"
