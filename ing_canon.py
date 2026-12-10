"""
재료 이름 통일 (14단계 재료 특징 · 웹 ‘바꿔서 만들기’ 근거에서 같이 씀)

Food.com 재료 이름은 같은 재료가 여러 이름으로 나뉘어 있다.
  eggs / egg / large eggs,  garlic / garlic cloves,  cinnamon / ground cinnamon,
  flour / all-purpose flour,  pepper / black pepper / fresh ground black pepper …
이대로 두면 한 재료의 효과가 여러 특징으로 쪼개지고(예: eggs +0.02, egg −0.05 처럼 반대로 나오기도 함)
상위 40개 재료 자리도 중복으로 차지한다.

규칙 (맛 · 영양 뜻이 바뀌는 수식어는 남김)
  1. 소문자 · 공백 정리
  2. 크기 · 손질 · 신선도 수식어 제거: fresh, large, chopped, minced, shredded, grated, sharp, extra virgin …
     ground 는 향신료 앞에서만 제거 (ground beef 같은 고기는 그대로)
     dried 는 허브 앞에서만 제거 (dried cranberries 는 그대로)
  3. 마지막 단어 복수형 → 단수 (eggs → egg, tomatoes → tomato, peaches → peach)
  4. 같은 재료 사전으로 합침 (아래 SAME)
  남기는 것: low sodium · reduced fat · fat-free · skim · unsalted · light · sugar-free 처럼
            나트륨 · 지방 · 당이 달라지는 수식어, 그리고 소금 · 설탕은 종류만 합침 (kosher salt → salt)
"""

import re

DROP = ["extra virgin", "extra-virgin", "extra large", "extra-large", "freshly", "fresh", "large", "medium", "small",
        "jumbo", "chopped", "minced", "diced", "shredded", "grated", "sliced", "finely", "coarsely", "sharp",
        "pure", "plain", "packed", "firmly packed", "boneless", "skinless", "cold", "warm", "hot water"]
MEATS = {"beef", "turkey", "pork", "chicken", "lamb", "veal", "sausage", "meat", "bison", "venison", "chuck"}
HERBS = {"thyme", "oregano", "basil", "parsley", "rosemary", "dill", "sage", "tarragon", "marjoram", "mint",
         "dill weed", "parsley flakes", "basil leaves", "oregano leaves", "thyme leaves", "rosemary leaves",
         "chives", "cilantro", "bay leaves", "bay leaf"}
KEEP_PLURAL = {"molasses", "oats", "grits", "greens", "hummus", "asparagus", "couscous", "swiss", "brussels",
               "leaves", "lentils", "chives", "noodles", "sprinkles", "capers", "molasses", "pancakes"}
IES = {"cherries": "cherry", "strawberries": "strawberry", "blueberries": "blueberry", "raspberries": "raspberry",
       "cranberries": "cranberry", "blackberries": "blackberry", "anchovies": "anchovy"}

SAME = {
    # 달걀 · 밀가루 · 후추 · 바닐라 · 마늘
    "large egg": "egg", "whole egg": "egg",
    "all-purpose flour": "flour", "all purpose flour": "flour", "unbleached all-purpose flour": "flour",
    "black pepper": "pepper", "ground pepper": "pepper", "black peppercorn": "pepper", "fresh ground pepper": "pepper",
    "vanilla extract": "vanilla", "vanilla essence": "vanilla",
    "garlic clove": "garlic", "clove garlic": "garlic", "clove of garlic": "garlic", "garlic glove": "garlic",
    # 소금 · 설탕 (종류만 합침 — 줄이는 대상 자체라 특징에서 빠짐)
    "kosher salt": "salt", "sea salt": "salt", "table salt": "salt", "coarse salt": "salt", "coarse sea salt": "salt",
    "fine sea salt": "salt", "coarse kosher salt": "salt", "iodized salt": "salt",
    "white sugar": "sugar", "granulated sugar": "sugar", "caster sugar": "sugar", "superfine sugar": "sugar",
    "granulated white sugar": "sugar", "cane sugar": "sugar",
    "light brown sugar": "brown sugar", "dark brown sugar": "brown sugar", "golden brown sugar": "brown sugar",
    "confectioners' sugar": "powdered sugar", "confectioners sugar": "powdered sugar", "icing sugar": "powdered sugar",
    "splenda sugar substitute": "splenda", "splenda granular": "splenda",
    # 기름 · 버터 · 우유 · 치즈
    "vegetable oil": "oil", "canola oil": "oil", "cooking oil": "oil", "salad oil": "oil",
    "salted butter": "butter", "whole milk": "milk",
    "parmesan": "parmesan cheese", "parmigiano-reggiano cheese": "parmesan cheese", "parmigiano-reggiano": "parmesan cheese",
    "cheddar": "cheddar cheese",
    # 채소 · 향신료
    "scallion": "green onion", "spring onion": "green onion", "yellow onion": "onion", "white onion": "onion",
    "gingerroot": "ginger", "ginger root": "ginger", "cayenne": "cayenne pepper",
    "flat-leaf parsley": "parsley", "italian parsley": "parsley", "parsley flakes": "parsley",
    "bay leaves": "bay leaf", "dill weed": "dill",
    # 기타
    "bicarbonate of soda": "baking soda", "corn starch": "cornstarch", "chicken stock": "chicken broth",
    "lean ground beef": "ground beef", "extra lean ground beef": "ground beef",
    "chicken breast half": "chicken breast", "chicken breast halve": "chicken breast",
    "mayo": "mayonnaise", "lemon, juice of": "lemon juice", "lime, juice of": "lime juice",
}


def _singular(w):
    if w in KEEP_PLURAL or len(w) <= 3:
        return w
    if w in IES:
        return IES[w]
    if w.endswith("ies"):
        return w
    if w.endswith("oes"):
        return w[:-2]
    if w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
        return w[:-1]
    return w


def canon(name):
    t = re.sub(r"\s+", " ", str(name).replace("_", " ").strip().lower())
    if t in SAME:
        return SAME[t]
    changed = True
    while changed:                                   # 앞쪽 수식어를 여러 개 연달아 벗김
        changed = False
        for d in sorted(DROP, key=len, reverse=True):
            if t.startswith(d + " ") and len(t) > len(d) + 1:
                t = t[len(d) + 1:]; changed = True
        if t.startswith("ground ") and t.split(" ", 1)[1].split(" ")[-1] not in MEATS:
            t = t[7:]; changed = True
        if t.startswith("dried ") and t[6:] in HERBS:
            t = t[6:]; changed = True
        if t.startswith("lean ") and "beef" in t:
            t = t[5:]; changed = True
    if t in SAME:
        return SAME[t]
    ws = t.split(" ")
    ws[-1] = _singular(ws[-1])
    t = " ".join(ws)
    return SAME.get(t, t)


if __name__ == "__main__":
    for x in ["eggs", "large eggs", "egg", "garlic cloves", "garlic", "ground cinnamon", "cinnamon",
              "all-purpose flour", "fresh ground black pepper", "pepper", "vanilla extract", "kosher salt",
              "granulated sugar", "light brown sugar", "unsalted butter", "low sodium soy sauce", "ground beef",
              "extra lean ground beef", "dried cranberries", "dried thyme", "tomatoes", "peaches", "green onions",
              "shredded sharp cheddar cheese", "extra virgin olive oil", "skim milk", "fat-free sour cream",
              "molasses", "fresh blueberries", "boneless skinless chicken breasts", "bay leaves", "cloves", "oats",
              "fresh parsley", "grated parmesan cheese", "vegetable oil", "baking soda", "brownies", "egg whites"]:
        print(f"{x:<36} → {canon(x)}")