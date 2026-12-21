# 4차시 임계값 옮기기: 상담 인원(상위 몇 %를 만날지)을 바꾸면 재현율과 정밀도가 어떻게 변하는지 봅니다.
#
# 실행 방법 (ADRIM 폴더에서):
#   python3 models/threshold_shift.py
#
# 입력: data/train.csv (학습용), data/valid.csv (채점용)
# 출력: 화면에 표만 출력 (파일은 만들지 않음)
#
# [무엇을 보나요?]
#   모델(로지스틱 회귀, 3차시 1위)이 매긴 위험 점수로 학생을 줄 세운 뒤, 위에서부터 자르는 선(임계값)을 옮깁니다.
#   - 재현율(Recall): 전체 위험군 중 상담 명단에 들어온 비율 → 많이 만날수록 올라감
#   - 정밀도(Precision): 상담 명단 중 실제 위험군 비율 → 많이 만날수록 보통 내려감
#   - '최대 재현율'은 상담 인원을 전부 위험군으로 채웠을 때의 재현율 (완벽한 모델의 점수)
#
# ※ test.csv 는 읽지 않습니다.

import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE / "preprocessing"))
sys.path.insert(0, str(BASE / "models"))
from pipeline import build_preprocessor, load_xy          # noqa: E402
from compare_models import RANDOM_STATE, recall_at_top     # noqa: E402  (3차시와 같은 채점 방법)

RATIOS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]   # 상담 인원: 전교생의 몇 %

if __name__ == "__main__":
    X_train, y_train = load_xy(BASE / "data" / "train.csv")
    X_valid, y_valid = load_xy(BASE / "data" / "valid.csv")

    # 3차시와 같은 로지스틱 회귀를 Train 으로 학습
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    pipe = Pipeline([("전처리", build_preprocessor(X_train.columns)), ("모델", model)])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_valid)[:, 1]

    rows = []
    for r in RATIOS:
        res = recall_at_top(y_valid, proba, ratio=r)
        best_recall = min(res["상담인원"], res["전체위험군"]) / res["전체위험군"]
        rows.append({
            "상담 비율": f"{r:.0%}",
            "상담인원": res["상담인원"],
            "찾은위험군": res["찾은위험군"],
            "재현율": round(res["Recall@10%"], 4),          # (함수 안 이름은 Recall@10% 지만 여기서는 각 비율의 재현율)
            "정밀도": round(res["Precision@10%"], 4),
            "최대 재현율": round(best_recall, 4),
        })

    table = pd.DataFrame(rows)
    print(f"Valid {len(y_valid):,}명, 위험군 {y_valid.sum():,}명 ({y_valid.mean():.1%}) / 모델: 로지스틱 회귀\n")
    print(table.to_string(index=False))
