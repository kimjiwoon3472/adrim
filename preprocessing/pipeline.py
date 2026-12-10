# 모델에 넣기 전에 데이터를 정리하는 '전처리기(Pipeline)'를 만드는 코드입니다.
#
# 실행 방법 (ADRIM 폴더에서, split_data.py 를 먼저 실행한 뒤):
#   python3 preprocessing/pipeline.py
#   → Train 으로 전처리기를 학습하고, Valid 에 적용해서 잘 정리됐는지 검사만 합니다. (파일은 만들지 않음)
#
# 다른 코드(모델 학습)에서는 이렇게 가져다 씁니다:
#   from pipeline import load_xy, build_preprocessor
#
# [전처리는 두 단계입니다]
#   1단계 '고정 규칙' : 데이터를 보지 않고 정해진 대로 바꾸는 것 (예: 9999 → 0)
#   2단계 'Train에서 배우는 처리' : 중앙값처럼 데이터에서 값을 구하는 것
#         → 이 값은 반드시 Train 에서만 구합니다. (CLAUDE.md 규칙)
#         → Valid/Test 에는 Train 에서 구한 값을 '그대로 적용'만 합니다.
#
# ※ test.csv 는 읽지 않습니다.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

BASE = Path(__file__).parent.parent  # 이 파일은 preprocessing 폴더 안에 있으므로 한 단계 위(ADRIM 폴더)가 기준
TARGET = "M_SAD"                     # 정답 열 (1 = 없다, 2 = 있다)

# ---------------------------------------------------------------------------
# 열 묶음 정리 (자세한 이유는 데이터 카드 참고)
# ---------------------------------------------------------------------------

# 입력에서 빼는 열: 부모 출생국 '직접 적은 나라 이름' (Train에서 99.9%가 빈칸)
DROP = ["E_BORN_F_E", "E_BORN_M_E"]

# A. 여러 개 고르기 (구강 용품): 골랐으면 1, 안 골랐으면(9999) 0
PICK_01 = ["O_OCP1", "O_OCP2", "O_OCP3", "O_OCP4", "O_OCP5"]

# A + E. 여러 개 고르기 (함께 사는 가족): '골랐음 / 안 골랐음 / 응답 안 함(8888)' 세 종류
FAMILY_PICK = ["E_FM_F_1", "E_FM_SF_2", "E_FM_M_3", "E_FM_SM_4", "E_FM_GF_5",
               "E_FM_GM_6", "E_FM_OBS_7", "E_FM_YBS_8", "E_FM_NO_9"]

# B. '해본 적 없음'이라 건너뛴 횟수·양 문항: 9999 → 0
NEVER_TO_0 = ["AC_DAYS", "AC_AMNT", "AC_DRUNK",
              "TC_DAYS", "TC_AMNT", "TC_EC_MN", "TC_HTP_MN", "TC_HTP_AMNT", "TC_QT_YR",
              "WC_MN_M01", "WC_MN_M02", "WC_MN_M03", "WC_MN_M04", "WC_MN_M05",
              "WC_MN_M11", "WC_MN_M08", "WC_MN_M09", "WC_MN_M10", "WC_MN_M12",
              "WC_FC_I", "O_SYMP1_1", "S_CONT"]

# C. 처음 시작한 학년 (1 = 초등학교 입학 전 … 13 = 고3): 9999(아직 안 해봄) → 14
FIRST_GRADE = ["AC_FAGE", "TC_FAGE", "TC_EC_FAGE", "TC_HTP_FAGE"]
NOT_YET = 14

# 빈칸 ②. 앞 문항에서 '안 함'을 골라 건너뛴 시간 문항: 빈칸 → 0분
BLANK_TO_0 = ["PA_VIG_MM", "PA_MOV_MM", "INT_SPWD_TM", "INT_SPWK_TM"]

# D + E. 부모 관련: 9999 → '해당 없음', 8888 → '응답 안 함' (종류 열)
PARENT = ["E_EDU_F", "E_KRN_F", "E_BORN_F", "E_EDU_M", "E_KRN_M", "E_BORN_M"]

# 보기 ①이 '해당 없음' 성격이거나, 원래 순서가 없는 문항 → 종류 열
NO_ORDER = ["AC_ACCESS", "TC_ACCESS", "I_SB_FR", "I_SB_BK", "I_SB_EX", "WC_MN"]

# 원래부터 글자로 된 정보 열과 순서 없는 문항 → 종류 열
INFO_CAT = ["CITY", "CTYPE", "CTYPE_SD", "MH", "SCHOOL", "STYPE", "E_RES"]

# 모든 종류 열 (2단계에서 종류마다 0/1 열로 쪼갬)
CATEGORY = INFO_CAT + PARENT + FAMILY_PICK + NO_ORDER

# 수면 시각: 시·분 8개 열을 '저녁 6시부터 몇 분 지났나'로 합치고, 잠잔 시간을 계산
#   (이름, 잠든 시, 잠든 분, 일어난 시, 일어난 분)
SLEEP_SRC = [
    ("주중", "M_SLP_HR", "M_SLP_MM", "M_WK_HR", "M_WK_MM"),
    ("주말", "M_SLP_HR_K", "M_SLP_MM_K", "M_WK_HR_K", "M_WK_MM_K"),
]
SLEEP_DROP = [c for _, *cols in SLEEP_SRC for c in cols]
SLEEP_WD = ["주중_잠든시각", "주중_일어난시각", "주중_수면시간"]   # 빈칸이 있는 쪽 → '빈칸이었음' 표시 추가
SLEEP_WE = ["주말_잠든시각", "주말_일어난시각", "주말_수면시간"]


# ---------------------------------------------------------------------------
# 1단계: 고정 규칙 (데이터를 보고 값을 구하지 않음 → Train/Valid/Test 모두 똑같이 적용)
# ---------------------------------------------------------------------------

def to_minutes_from_6pm(hour, minute):
    """'몇 시 몇 분'을 '저녁 6시부터 몇 분 지났나'로 바꿉니다.
    예) 23시 30분 → 330분, 24시(자정) → 360분, 1시 30분 → 450분, 7시 → 780분
    이렇게 하면 자정을 넘겨도 늦게 잘수록 숫자가 커집니다."""
    return ((hour - 18) % 24) * 60 + minute


def apply_fixed_rules(df):
    df = df.copy()

    df = df.drop(columns=DROP)

    for c in PICK_01:
        df[c] = np.where(df[c] == 9999, 0, 1)

    for c in FAMILY_PICK:
        df[c] = df[c].map({9999: "안 골랐음", 8888: "응답 안 함"}).fillna("골랐음")

    for c in NEVER_TO_0:
        df[c] = df[c].replace(9999, 0)

    # 빈칸(해봤는데 값이 지워진 학생)은 그대로 두고, 2단계에서 경험자 중앙값으로 채움
    for c in FIRST_GRADE:
        df[c] = df[c].replace(9999, NOT_YET)

    for c in BLANK_TO_0:
        df[c] = df[c].fillna(0)

    for c in PARENT:
        df[c] = df[c].replace({9999: "해당 없음", 8888: "응답 안 함"})

    df["SCHOOL"] = df["SCHOOL"].fillna("세종(값 없음)")

    # 수면 시각 → 분 단위 한 열로 합치기 + 잠잔 시간 계산
    # 주말 잠든 시각이 9~12시면 밤 9~12시(21~24시)로 고침
    #   예) '12시 잠 → 8시 기상'이 20시간 수면이 되는 문제. 자정을 '12시'로 적은 것으로 판단함.
    #   (주중은 범위를 벗어난 응답이 원자료에서 이미 지워져 있어서 고치지 않음)
    df["M_SLP_HR_K"] = df["M_SLP_HR_K"].where(~df["M_SLP_HR_K"].between(9, 12), df["M_SLP_HR_K"] + 12)

    # 주말 잠든 시각이 13~14시면 새벽 1~2시로 고침
    #   예) '13시 잠 → 9시 기상'이 20시간 수면이 되는 문제. 새벽 1~2시를 13~14시로 적은 것으로 판단함.
    df["M_SLP_HR_K"] = df["M_SLP_HR_K"].where(~df["M_SLP_HR_K"].between(13, 14), df["M_SLP_HR_K"] - 12)

    # 주말 잠든 시각과 일어난 시각의 '시'가 같으면(예: 8시 잠 → 8시 기상) 잠든 시각이 밤이 되도록 해석
    #   - 잠든 시각이 낮(6~17시)이면 → 잠든 시각을 12시간 옮겨 밤으로 (8시 → 20시, 15시 → 새벽 3시)
    #   - 잠든 시각이 이미 밤(18~24시, 1~5시)이면 → 잠든 시각은 그대로 두고 일어난 시각을 12시간 뒤로
    #     (예: 1시 잠 → 1시 기상 은 '새벽 1시 잠 → 낮 1시 기상'으로 봄)
    #   어느 쪽이든 '밤에 자서 약 12시간 뒤 일어남'으로 해석하는 것이라 수면 시간은 같음
    bed_h, wake_h = df["M_SLP_HR_K"], df["M_WK_HR_K"]
    same = bed_h == wake_h
    bed_is_day = bed_h.between(6, 17)
    df.loc[same & bed_is_day, "M_SLP_HR_K"] = (bed_h + 12 - 1) % 24 + 1          # 1~24 범위 유지
    df.loc[same & ~bed_is_day, "M_WK_HR_K"] = (wake_h + 12 - 1) % 24 + 1

    new_cols = {}
    for name, sh, sm, wh, wm in SLEEP_SRC:
        bed = to_minutes_from_6pm(df[sh], df[sm])
        wake = to_minutes_from_6pm(df[wh], df[wm])
        new_cols[f"{name}_잠든시각"] = bed
        new_cols[f"{name}_일어난시각"] = wake
        new_cols[f"{name}_수면시간"] = (wake - bed) % (24 * 60)   # 일어난 시각이 더 이르면 하루(1440분)를 더함
    df = pd.concat([df.drop(columns=SLEEP_DROP), pd.DataFrame(new_cols)], axis=1)

    # 종류 열은 모두 글자로 통일 (숫자 1과 글자 '해당 없음'이 섞이면 0/1 쪼개기가 안 됨)
    # 빈칸(E_RES 등)은 빈칸 그대로 두고 2단계에서 채움
    for c in CATEGORY:
        df[c] = df[c].map(lambda v: v if isinstance(v, str) or pd.isna(v) else str(int(v))).astype(object)

    return df


# ---------------------------------------------------------------------------
# 2단계에서 쓰는 작은 도구: '처음 시작한 학년' 빈칸 채우기
# ---------------------------------------------------------------------------

class FillWithExperiencedMedian(BaseEstimator, TransformerMixin):
    """처음 시작한 학년의 빈칸을 '해본 학생들(1~13)'의 중앙값으로 채웁니다.

    왜 일반 중앙값을 안 쓰나요?
      이 열은 70~97%가 14(아직 안 해봄)라서, 그냥 중앙값을 구하면 14가 나옵니다.
      그런데 빈칸인 학생은 모두 '해봤다'고 답한 학생이라서 14로 채우면 뜻이 정반대가 됩니다.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.medians_ = {c: X.loc[X[c] < NOT_YET, c].median() for c in X.columns}  # Train 에서만 구함
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, m in self.medians_.items():
            X[c] = X[c].fillna(m)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else list(self.medians_), dtype=object)


# ---------------------------------------------------------------------------
# 전처리기 만들기
# ---------------------------------------------------------------------------

def load_xy(path):
    """CSV 를 읽어서 입력(X)과 정답(y: 위험군이면 1, 아니면 0)으로 나눕니다."""
    df = pd.read_csv(path, low_memory=False)
    y = (df[TARGET] == 2).astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def build_preprocessor(X_columns):
    """1단계(고정 규칙) + 2단계(Train에서 배우는 처리)를 하나로 묶은 Pipeline 을 돌려줍니다."""
    after_fixed = apply_fixed_rules(pd.DataFrame(columns=X_columns, dtype=float)).columns
    special = set(CATEGORY) | set(FIRST_GRADE) | set(SLEEP_WD)
    numeric = [c for c in after_fixed if c not in special]   # 나머지는 모두 숫자 열

    step2 = ColumnTransformer([
        # 숫자 열: 빈칸 ①은 Train 중앙값으로 채우고, 크기를 맞춤(표준화)
        ("숫자", Pipeline([
            ("중앙값채우기", SimpleImputer(strategy="median")),
            ("크기맞추기", StandardScaler()),
        ]), numeric),

        # 처음 시작한 학년: 빈칸은 '해본 학생들'의 중앙값으로 채우고 크기 맞추기
        ("처음학년", Pipeline([
            ("경험자중앙값채우기", FillWithExperiencedMedian()),
            ("크기맞추기", StandardScaler()),
        ]), FIRST_GRADE),

        # 주중 수면: 중앙값으로 채우고 '빈칸이었음' 표시(0/1) 추가, 크기 맞추기
        ("주중수면", Pipeline([
            ("중앙값채우기", SimpleImputer(strategy="median", add_indicator=True)),
            ("크기맞추기", StandardScaler()),
        ]), SLEEP_WD),

        # 종류 열: 빈칸은 Train 에서 가장 많은 종류로 채우고, 종류마다 0/1 열로 쪼갬
        ("종류", Pipeline([
            ("최빈값채우기", SimpleImputer(strategy="most_frequent")),
            ("쪼개기", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORY),
    ])

    return Pipeline([
        ("고정규칙", FunctionTransformer(apply_fixed_rules)),
        ("Train에서배우기", step2),
    ]).set_output(transform="pandas")


# ---------------------------------------------------------------------------
# 직접 실행하면: Train 으로 학습 → Valid 에 적용 → 검사
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    X_train, y_train = load_xy(BASE / "data" / "train.csv")
    X_valid, y_valid = load_xy(BASE / "data" / "valid.csv")

    pre = build_preprocessor(X_train.columns)
    Xt_train = pre.fit_transform(X_train)   # 기준값(중앙값 등)은 여기서, Train 으로만 구함
    Xt_valid = pre.transform(X_valid)       # Valid 에는 적용만 함

    print(f"원래 입력 열 수: {X_train.shape[1]}  →  전처리 후 열 수: {Xt_train.shape[1]}")
    for name, Xt in [("Train", Xt_train), ("Valid", Xt_valid)]:
        n_blank = int(Xt.isna().sum().sum())
        print(f"[{name}] 행 {Xt.shape[0]:,} / 남은 빈칸 {n_blank}")
        assert n_blank == 0, "빈칸이 남아 있음"

    # 9999·8888 이 남지 않았는지는 1단계 결과(표준화 전)에서 확인
    for name, X in [("Train", X_train), ("Valid", X_valid)]:
        fixed = apply_fixed_rules(X)
        num = fixed.select_dtypes("number")
        left = int(num.isin([9999, 8888]).sum().sum())
        print(f"[{name}] 1단계 후 남은 9999·8888 개수: {left}")
        assert left == 0, "9999·8888 이 남아 있음"

    # Train 에서 구한 기준값 몇 가지
    fill = pre.named_steps["Train에서배우기"].named_transformers_["처음학년"].named_steps["경험자중앙값채우기"]
    print("처음 시작한 학년 빈칸 채우는 값(경험자 중앙값):", {k: float(v) for k, v in fill.medians_.items()})

    # 수면 시간 확인 (Train): 너무 짧거나 긴 값이 몇 명인지
    fixed_train = apply_fixed_rules(X_train)
    for c in ["주중_수면시간", "주말_수면시간"]:
        s = fixed_train[c].dropna() / 60
        print(f"[Train] {c}: 중앙값 {s.median():.1f}시간 / 3시간 미만 {int((s < 3).sum())}명 / 14시간 초과 {int((s > 14).sum())}명")
