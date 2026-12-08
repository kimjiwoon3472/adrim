# 데이터를 Train / Valid / Test 세 묶음으로 나누는 코드입니다. (70% / 15% / 15%)
#
# 실행 방법 (ADRIM 폴더에서, drop_columns.py 를 먼저 실행한 뒤):
#   python3 preprocessing/split_data.py
#
# 입력: data/kyrbs2025_dropped.csv
# 출력: data/train.csv, data/valid.csv, data/test.csv
#
# ※ test.csv 는 '최종 판정' 때 단 한 번만 읽습니다. 이 코드는 만들기만 하고 다시 읽지 않습니다.
#
# [층화 분할이란?]
# 그냥 무작위로 나누면 우연히 어떤 묶음에 특정 지역이나 위험군이 몰릴 수 있습니다.
# 그래서 '지역 × 학교급 × 학교유형 × 정답' 조합마다 따로 70:15:15로 나눠서,
# 세 묶음 모두 지역·학교 종류·위험군 비율이 전체와 거의 같아지도록 합니다.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent.parent  # 이 파일은 preprocessing 폴더 안에 있으므로 한 단계 위(ADRIM 폴더)가 기준
SRC = BASE / "data" / "kyrbs2025_dropped.csv"
OUT_DIR = BASE / "data"

RANDOM_STATE = 42          # CLAUDE.md 규칙: 항상 42로 고정
TARGET = "M_SAD"           # 정답 열 (1 = 없다, 2 = 있다)
VALID_RATIO = 0.15
TEST_RATIO = 0.15
MIN_GROUP = 20             # 이보다 적은 조합은 기준을 한 단계 넓힘

# 1. 데이터 읽기
#    E_BORN_F_E 같은 글자 열이 섞여 있어서 low_memory=False 로 한 번에 읽습니다.
df = pd.read_csv(SRC, encoding="utf-8-sig", low_memory=False)
print(f"전체: {len(df)}명")

# 2. 층화 기준(묶음 이름) 만들기 - 나누는 데만 쓰고 파일에는 저장하지 않습니다.
#    세종시는 학교급(SCHOOL)이 비어 있어서(이용지침서) 학교구분(MH: 고등학교)으로 채워 씁니다.
school = df["SCHOOL"].fillna(df["MH"])
target = df[TARGET].astype(int).astype(str)
fine = df["CITY"] + "|" + school + "|" + df["STYPE"] + "|" + target    # 지역×학교급×학교유형×정답
coarse = df["CITY"] + "|" + school + "|" + target                        # 지역×학교급×정답

# 인원이 너무 적은 조합은 70:15:15로 나눌 수 없으므로 넓은 기준으로 바꿉니다.
fine_counts = fine.map(fine.value_counts())
strata = fine.where(fine_counts >= MIN_GROUP, coarse)
print(f"층화 묶음: {strata.nunique()}개 "
      f"(넓은 기준으로 바꾼 학생 {int((fine_counts < MIN_GROUP).sum())}명)")

# 3. 두 번에 걸쳐 나누기
#    (1) 전체 → Test 15% / 나머지 85%
#    (2) 나머지 85% → Valid 15% / Train 70%   (0.15 / 0.85 만큼 떼어 냄)
rest, test = train_test_split(
    df, test_size=TEST_RATIO, stratify=strata, random_state=RANDOM_STATE
)
train, valid = train_test_split(
    rest,
    test_size=VALID_RATIO / (1 - TEST_RATIO),
    stratify=strata.loc[rest.index],
    random_state=RANDOM_STATE,
)

# 4. 잘 나뉘었는지 확인 (파일로 저장하기 전에, 지금 메모리에 있는 표로 확인)
parts = {"Train": train, "Valid": valid, "Test": test}
assert sum(len(p) for p in parts.values()) == len(df), "학생 수가 맞지 않습니다!"
assert not (set(train.index) & set(valid.index) | set(train.index) & set(test.index)
            | set(valid.index) & set(test.index)), "두 묶음에 같은 학생이 들어갔습니다!"

print("\n[묶음 크기와 위험군 비율]")
for name, p in parts.items():
    print(f"  {name:5s}: {len(p):6d}명 ({len(p) / len(df):5.1%}) | 위험군(M_SAD=2) {(p[TARGET] == 2).mean():.2%}")

print("\n[전체 비율과 가장 크게 차이 나는 정도 (%p)]")
for col, values in [("지역 CITY", df["CITY"]), ("학교급 SCHOOL", school), ("학교유형 STYPE", df["STYPE"])]:
    whole = values.value_counts(normalize=True)
    worst = max(
        (values.loc[p.index].value_counts(normalize=True).reindex(whole.index, fill_value=0) - whole).abs().max()
        for p in parts.values()
    )
    print(f"  {col}: 최대 {worst * 100:.2f}%p")

# 5. 저장 (원래 순서대로 정렬해서 저장)
for name, p in parts.items():
    path = OUT_DIR / f"{name.lower()}.csv"
    p.sort_index().to_csv(path, index=False, encoding="utf-8-sig")
    print(f"저장: {path}")
