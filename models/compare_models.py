# 3차시: 기준선 2개 + 모델 5개를 같은 Valid로 채점해서 순위표(scoreboard.csv)를 만드는 코드입니다.
#
# 실행 방법 (ADRIM 폴더에서, split_data.py 를 먼저 실행한 뒤):
#   python3 models/compare_models.py
#
# 입력: data/train.csv (학습용), data/valid.csv (채점용)
# 출력: docs/scoreboard.csv
#
# ※ test.csv 는 읽지 않습니다. ('최종 판정' 때 한 번만 사용)
#
# [채점 방법: Recall@10%]
#   1) 모든 학생에게 '위험 점수'를 매깁니다. (모델은 위험군일 확률, 사람 규칙은 100점 만점 점수)
#   2) 점수가 높은 순서로 줄 세웁니다. 점수가 같으면 무작위로 순서를 정합니다. (random_state=42)
#   3) 위에서부터 10%만 상담한다고 보고, 전체 위험군 중 그 안에 들어온 비율을 계산합니다.

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE = Path(__file__).parent.parent  # 이 파일은 models 폴더 안에 있으므로 한 단계 위(ADRIM 폴더)가 기준
sys.path.insert(0, str(BASE / "preprocessing"))
from pipeline import build_preprocessor, load_xy  # noqa: E402  (2차시에 만든 전처리기)

RANDOM_STATE = 42   # CLAUDE.md 규칙: 항상 42로 고정
TOP_RATIO = 0.10    # 상담할 수 있는 비율: 전교생의 10%


# ---------------------------------------------------------------------------
# 채점 도구
# ---------------------------------------------------------------------------

def recall_at_top(y_true, score, ratio=TOP_RATIO):
    """점수 상위 ratio(10%) 안에 들어온 위험군 수와 Recall, Precision 을 계산합니다."""
    y_true = np.asarray(y_true)
    n_pick = int(np.ceil(len(y_true) * ratio))                # 상담할 인원 (Valid 8,126명 → 813명)
    tie_break = np.random.default_rng(RANDOM_STATE).random(len(y_true))   # 동점일 때 쓸 무작위 순서
    order = np.lexsort((tie_break, -np.asarray(score, dtype=float)))      # 점수 높은 순, 같으면 무작위 순
    picked = order[:n_pick]
    found = int(y_true[picked].sum())                        # 뽑은 학생 중 진짜 위험군 수
    return {
        "Recall@10%": found / y_true.sum(),                  # 전체 위험군 중 찾은 비율 (1순위 지표)
        "Precision@10%": found / n_pick,                     # 뽑은 학생 중 위험군 비율 (참고)
        "상담인원": n_pick,
        "찾은위험군": found,
        "전체위험군": int(y_true.sum()),
    }


# ---------------------------------------------------------------------------
# 기준선 2: 사람 규칙 (docs/cards/사람_규칙.md 의 점수표를 그대로 옮김)
# ---------------------------------------------------------------------------

def points(series, table):
    """보기 번호 → 점수 표에 따라 점수를 매깁니다. 표에 없는 답(9999, 8888, 빈칸 포함)은 0점."""
    return series.map(table).fillna(0)


def human_rule_score(X):
    """학생마다 사람 규칙 점수(100점 만점)를 계산합니다. 원래 설문 값(전처리 전)을 사용합니다."""
    s = pd.Series(0.0, index=X.index)

    # 스트레스: ① 대단히 많이 3, ② 많이 2, ③ 조금 1 → × 10
    s += points(X["M_STR"], {1: 3, 2: 2, 3: 1}) * 10

    # 흡연 날 수: 일반담배·액상형·궐련형 중 가장 많은 쪽, ⑦ 매일 6 … ② 월 1~2일 1 → × 2
    days_table = {7: 6, 6: 5, 5: 4, 4: 3, 3: 2, 2: 1}
    tc_days = pd.concat([points(X[c], days_table) for c in ["TC_DAYS", "TC_EC_MN", "TC_HTP_MN"]], axis=1).max(axis=1)
    s += tc_days * 2

    # 흡연 양: 일반담배·궐련형 중 가장 많은 쪽, ⑥ 20개비 이상 6 … ① 1개비 미만 1 → × 2
    amnt_table = {6: 6, 5: 5, 4: 4, 3: 3, 2: 2, 1: 1}
    tc_amnt = pd.concat([points(X[c], amnt_table) for c in ["TC_AMNT", "TC_HTP_AMNT"]], axis=1).max(axis=1)
    s += tc_amnt * 2

    # 음주 날 수: ⑦ 매일 6 … ② 월 1~2일 1 → × 2
    s += points(X["AC_DAYS"], days_table) * 2

    # 음주 양: ⑤ 소주 2병 이상 5 … ① 소주 1~2잔 1 → × 2
    s += points(X["AC_AMNT"], {5: 5, 4: 4, 3: 3, 2: 2, 1: 1}) * 2

    # 경제 상태: ⑤ 하 3, ④ 중하 2, ③ 중 1 → × 2
    low_table = {5: 3, 4: 2, 3: 1}
    s += points(X["E_SES"], low_table) * 2

    # 거주 형태: ⑤ 보육시설 3 → × 2
    s += points(X["E_RES"], {5: 3}) * 2

    # 친부모: 둘 다 같이 살지 않음 3, 한 명만 같이 삶 2, 가족 문항 응답 안 함(8888) 1 → × 2
    #   (아버지 E_FM_F_1 은 고르면 1, 어머니 E_FM_M_3 은 고르면 3, 안 고르면 9999)
    father_no = X["E_FM_F_1"] == 9999
    mother_no = X["E_FM_M_3"] == 9999
    no_answer = (X["E_FM_F_1"] == 8888) | (X["E_FM_M_3"] == 8888)
    family = np.select([no_answer, father_no & mother_no, father_no | mother_no], [1, 3, 2], default=0)
    s += family * 2

    # 성적: ⑤ 하 3, ④ 중하 2, ③ 중 1 → × 2
    s += points(X["E_S_RCRD"], low_table) * 2

    return s


# ---------------------------------------------------------------------------
# 모델 5개 (설정은 기본값, random_state 만 고정)
# ---------------------------------------------------------------------------

def make_models():
    return {
        # max_iter: 기본값(100번)으로는 학습이 끝까지 안 되는 경우가 있어서 반복 횟수만 늘림
        "로지스틱 회귀": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(),                          # 가장 비슷한 학생 5명을 봄 (기본값)
        "결정 트리": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "랜덤 포레스트": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    }


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    X_train, y_train = load_xy(BASE / "data" / "train.csv")
    X_valid, y_valid = load_xy(BASE / "data" / "valid.csv")
    print(f"Train {len(X_train):,}명 / Valid {len(X_valid):,}명 (Valid 위험군 {y_valid.sum():,}명)")

    rows = []

    # 기준선 1: 아무것도 안 함 → 아무 정보 없이 무작위로 점수를 줌
    random_score = np.random.default_rng(RANDOM_STATE).random(len(X_valid))
    rows.append({"이름": "무작위", "구분": "기준선 1", **recall_at_top(y_valid, random_score)})

    # 기준선 2: 사람 규칙 (학습 없이 점수표만 사용)
    rule_valid = human_rule_score(X_valid)
    assert human_rule_score(X_train).max() <= 100, "사람 규칙 점수가 100점을 넘음"
    rows.append({"이름": "사람 규칙", "구분": "기준선 2", **recall_at_top(y_valid, rule_valid)})

    # 모델 5개: 전처리기 + 모델을 하나의 Pipeline 으로 묶어 Train 으로만 학습
    for name, model in make_models().items():
        pipe = Pipeline([("전처리", build_preprocessor(X_train.columns)), ("모델", model)])
        pipe.fit(X_train, y_train)                          # 중앙값 등 기준값도 여기서 Train 으로만 구함
        proba = pipe.predict_proba(X_valid)[:, 1]           # Valid 학생마다 위험군일 확률
        result = recall_at_top(y_valid, proba)
        rows.append({"이름": name, "구분": "모델", **result})
        print(f"  {name:8s} Recall@10% = {result['Recall@10%']:.4f}")

    # 순위표: Recall@10% 높은 순
    board = pd.DataFrame(rows).sort_values("Recall@10%", ascending=False).reset_index(drop=True)
    board.insert(0, "순위", board.index + 1)
    board["Recall@10%"] = board["Recall@10%"].round(4)
    board["Precision@10%"] = board["Precision@10%"].round(4)
    board["채점 데이터"] = "Valid"
    board["실행 시각"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    board.to_csv(BASE / "docs" / "scoreboard.csv", index=False, encoding="utf-8-sig")

    print()
    print(board[["순위", "이름", "구분", "Recall@10%", "Precision@10%", "찾은위험군", "상담인원"]].to_string(index=False))
    print(f"\n저장: {BASE / 'docs' / 'scoreboard.csv'}")
