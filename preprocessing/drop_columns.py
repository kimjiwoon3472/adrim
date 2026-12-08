# 원본 데이터에서 '뜻으로 봤을 때 쓰면 안 되는 열'을 빼고 새 CSV 파일로 저장하는 코드입니다.
#
# 실행 방법 (ADRIM 폴더에서):
#   python3 preprocessing/drop_columns.py
#
# 입력: data/original/kyrbs2025.sas7bdat  (원본, 절대 수정하지 않음)
# 출력: data/kyrbs2025_dropped.csv
#
# 이 단계는 데이터를 나누기(Train/Valid/Test) '전'에 해도 됩니다.
# 숫자를 계산해서 고르는 게 아니라, 코드북에 적힌 '문항의 뜻'만 보고 정한 목록이기 때문입니다.
# (숫자로 하는 누수 검사는 나중에 Train 데이터에서만 합니다.)

from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent.parent  # 이 파일은 preprocessing 폴더 안에 있으므로 한 단계 위(ADRIM 폴더)가 기준
SRC = BASE / "data" / "original" / "kyrbs2025.sas7bdat"
DST = BASE / "data" / "kyrbs2025_dropped.csv"

# 정답 열: 모델이 맞혀야 할 답이므로 파일에 남겨 둡니다.
TARGET = "M_SAD"  # 최근 12개월 동안 2주 내내 슬프거나 절망감 (1 = 없다, 2 = 있다)

# 빼는 열 목록과 이유
DROP_COLUMNS = {
    # [A] 정답을 미리 알려 주는 열 (주제 카드에서 제외하기로 한 자살 관련 문항)
    "M_SUI_CON": "자살 생각 - 우울감과 거의 같은 위험 신호",
    "M_SUI_PLN": "자살 계획 - 우울감과 거의 같은 위험 신호",
    "M_SUI_ATT": "자살 시도 - 우울감과 거의 같은 위험 신호",
    # [A] 학생의 특성이 아닌 열
    "OBS": "학생 고유번호",
    # [B] 조사 관리용 열
    "mod_d": "DB 수정일 (모든 학생이 같은 값)",
    "YEAR": "조사연도 (모든 학생이 2025)",
    "W": "가중치 (전국 통계 추정용)",
    "STRATA": "표본설계 층 번호",
    "STRATA_NM": "표본설계 층 이름",
    "CLUSTER": "표본으로 뽑힌 학교 번호",
    "GROUP": "표본설계 지역군",
}

# 1. 원본 읽기 (한글이 깨지지 않도록 cp949)
df = pd.read_sas(SRC, encoding="cp949")
print(f"원본: {df.shape[0]}행 × {df.shape[1]}열")

# 2. 실수로 정답 열을 빼는 일이 없도록 확인
assert TARGET not in DROP_COLUMNS, "정답 열은 빼면 안 됩니다!"
missing = [c for c in DROP_COLUMNS if c not in df.columns]
assert not missing, f"원본에 없는 열 이름이 목록에 있습니다: {missing}"

# 3. 열 빼기 (행은 하나도 건드리지 않음, 9999·빈칸 같은 값도 그대로 둠)
result = df.drop(columns=list(DROP_COLUMNS))

# 4. CSV로 저장
#    utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않는 저장 방식
result.to_csv(DST, index=False, encoding="utf-8-sig")

print(f"뺀 열 {len(DROP_COLUMNS)}개: {', '.join(DROP_COLUMNS)}")
print(f"결과: {result.shape[0]}행 × {result.shape[1]}열  (정답 열 {TARGET} 포함)")
print(f"저장 위치: {DST}")
