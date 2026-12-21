# 누수 검사: '정답을 미리 알려 주는 열'이 남아 있지 않은지 Train 데이터로 확인하는 코드입니다.
#
# 실행 방법 (ADRIM 폴더에서):
#   python3 preprocessing/leak_check.py
#
# [검사 방법]
#   열 하나만 가지고 학생을 줄 세웠을 때, 상위 10% 안에 위험군이 얼마나 들어오는지(Recall@10%)를 잽니다.
#   열 하나만으로 '모든 열을 쓴 모델'만큼 잘 맞힌다면, 그 열은 정답과 거의 같은 내용일 수 있습니다.
#     - 답의 종류가 20개 이하인 열: 그 답을 고른 학생들의 위험군 비율이 높은 순서로 줄 세움
#     - 답의 종류가 많은 열(키, 분 단위 시간 등): 값이 큰 순서 / 작은 순서 중 더 잘 맞는 쪽
#   9999, 8888, 빈칸도 하나의 답으로 그대로 둡니다. (전처리 전 원래 값으로 검사)
#
# ※ Train 만 읽습니다. Valid·Test 는 읽지 않습니다.

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent.parent
TARGET = "M_SAD"
RANDOM_STATE = 42
TOP_RATIO = 0.10
MANY_VALUES = 20   # 답의 종류가 이보다 많으면 '값 크기 순서'로 줄 세움


def recall_at_top(y, score):
    """점수가 높은 상위 10% 안에 들어온 위험군 비율. 동점은 무작위(42)로 순서를 정함."""
    n_pick = int(np.ceil(len(y) * TOP_RATIO))
    tie_break = np.random.default_rng(RANDOM_STATE).random(len(y))
    order = np.lexsort((tie_break, -np.asarray(score, dtype=float)))
    return y[order[:n_pick]].sum() / y.sum()


if __name__ == "__main__":
    df = pd.read_csv(BASE / "data" / "train.csv", low_memory=False)
    y = (df[TARGET] == 2).astype(int).to_numpy()
    X = df.drop(columns=[TARGET])

    rows = []
    for col in X.columns:
        v = X[col]
        n_values = v.nunique(dropna=False)
        if n_values <= MANY_VALUES:
            # 답마다 위험군 비율을 구해서 그 비율을 점수로 사용
            key = v.astype(str)                       # 빈칸(nan)도 하나의 답으로
            rate = pd.Series(y, index=v.index).groupby(key).mean()
            score = key.map(rate)
            how = "답별 위험군 비율"
            top_answer = rate.idxmax()
            top_rate = rate.max()
            top_n = int((key == top_answer).sum())
        else:
            num = pd.to_numeric(v, errors="coerce")
            up = recall_at_top(y, num.fillna(num.min() - 1))      # 클수록 위험
            down = recall_at_top(y, -num.fillna(num.max() + 1))   # 작을수록 위험
            score = num.fillna(num.min() - 1) if up >= down else -num.fillna(num.max() + 1)
            how = "값이 큰 순서" if up >= down else "값이 작은 순서"
            top_answer, top_rate, top_n = "-", np.nan, np.nan
        rows.append({
            "열": col,
            "Recall@10%": recall_at_top(y, score),
            "줄 세운 방법": how,
            "답 종류 수": n_values,
            "위험군 비율이 가장 높은 답": top_answer,
            "그 답의 위험군 비율": top_rate,
            "그 답을 고른 학생 수": top_n,
        })

    table = pd.DataFrame(rows).sort_values("Recall@10%", ascending=False).reset_index(drop=True)
    table.index += 1
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(f"Train {len(df):,}명, 위험군 {y.sum():,}명 ({y.mean():.1%}) / 상위 10% = {int(np.ceil(len(y) * TOP_RATIO)):,}명")
    print("참고: 무작위 약 0.10, 완벽하게 맞히면 약 0.39, 모든 열을 쓴 로지스틱 회귀(Valid) 0.2633\n")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
