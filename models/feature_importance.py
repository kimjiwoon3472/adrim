# 4차시 특성 중요도: 최종 모델(로지스틱 회귀)이 어떤 열을 중요하게 봤는지 확인합니다.
#
# 실행 방법 (ADRIM 폴더에서):
#   python3 models/feature_importance.py
#
# 입력: data/train.csv (학습용), data/valid.csv (확인용)
# 출력: 화면에 표만 출력 (파일은 만들지 않음)
#
# [방법 1: 섞어 보기 (순열 중요도)]
#   Valid 에서 어떤 열(또는 열 묶음)의 값을 학생끼리 무작위로 섞어서, 그 열을 '쓸모없게' 만듭니다.
#   그러면 Recall@10% 가 얼마나 떨어지는지 봅니다. 많이 떨어질수록 모델이 그 열에 많이 의지했다는 뜻입니다.
#   (섞는 것은 우연에 따라 결과가 달라지므로 여러 번 섞어서 평균을 냅니다. random_state=42)
#
# [방법 2: 가중치 보기 (계수)]
#   로지스틱 회귀는 전처리된 열마다 가중치를 하나씩 배웁니다.
#   + 이면 그 값이 클수록 위험군 쪽, - 이면 그 값이 클수록 비위험군 쪽입니다.
#   숫자 열은 표준화되어 있어 서로 크기를 비교할 수 있지만, 종류 열(0/1)은 단위가 달라 바로 비교하기 어렵습니다.
#
# ※ test.csv 는 읽지 않습니다.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE / "preprocessing"))
sys.path.insert(0, str(BASE / "models"))
from pipeline import build_preprocessor, load_xy          # noqa: E402
from compare_models import RANDOM_STATE, recall_at_top     # noqa: E402

N_REPEAT_GROUP = 10   # 묶음마다 섞는 횟수
N_REPEAT_COL = 5      # 열마다 섞는 횟수


def make_groups(columns):
    """학생이 예상한 항목(스트레스, 가정 상황, 흡연, 음주)과 사람 규칙의 성적, 주제의 수면으로 열을 묶습니다."""
    cols = list(columns)
    return {
        "스트레스": ["M_STR"],
        "가정 상황": ["E_SES", "E_RES", "A_FM"] + [c for c in cols if c.startswith(("E_FM_", "E_EDU_", "E_KRN_", "E_BORN_"))],
        "흡연": [c for c in cols if c.startswith("TC_") and not c.startswith("TC_SND")],   # 간접흡연(TC_SND)은 제외
        "음주": [c for c in cols if c.startswith("AC_")],
        "성적": ["E_S_RCRD"],
        "수면": [c for c in cols if c.startswith(("M_SLP", "M_WK"))],
    }


def drop_when_shuffled(pipe, X, y, cols, n_repeat, seed):
    """cols 를 학생끼리 섞었을 때 Recall@10% 가 평균 얼마나 떨어지는지 계산합니다."""
    base = recall_at_top(y, pipe.predict_proba(X)[:, 1])["Recall@10%"]
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_repeat):
        X_shuffled = X.copy()
        order = rng.permutation(len(X))
        X_shuffled[cols] = X[cols].to_numpy()[order]      # 묶음 안의 열은 같은 순서로 섞음 (한 학생의 답끼리는 유지)
        score = recall_at_top(y, pipe.predict_proba(X_shuffled)[:, 1])["Recall@10%"]
        drops.append(base - score)
    return float(np.mean(drops)), float(np.std(drops))


if __name__ == "__main__":
    X_train, y_train = load_xy(BASE / "data" / "train.csv")
    X_valid, y_valid = load_xy(BASE / "data" / "valid.csv")

    pipe = Pipeline([
        ("전처리", build_preprocessor(X_train.columns)),
        ("모델", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),   # 3차시와 같은 설정
    ])
    pipe.fit(X_train, y_train)
    base = recall_at_top(y_valid, pipe.predict_proba(X_valid)[:, 1])["Recall@10%"]
    print(f"로지스틱 회귀 Valid Recall@10% (섞기 전): {base:.4f}\n")

    # 방법 1-1: 항목(묶음)별
    rows = []
    for name, cols in make_groups(X_valid.columns).items():
        mean, std = drop_when_shuffled(pipe, X_valid, y_valid, cols, N_REPEAT_GROUP, RANDOM_STATE)
        rows.append({"항목": name, "열 수": len(cols), "섞었을 때 Recall@10% 감소": round(mean, 4), "흔들림(표준편차)": round(std, 4)})
    groups = pd.DataFrame(rows).sort_values("섞었을 때 Recall@10% 감소", ascending=False).reset_index(drop=True)
    groups.index += 1
    print(f"[방법 1-1] 항목별로 섞었을 때 (각 {N_REPEAT_GROUP}번 평균)")
    print(groups.to_string())

    # 방법 1-2: 열 하나씩
    rows = []
    for col in X_valid.columns:
        mean, std = drop_when_shuffled(pipe, X_valid, y_valid, [col], N_REPEAT_COL, RANDOM_STATE)
        rows.append({"열": col, "섞었을 때 Recall@10% 감소": round(mean, 4), "흔들림(표준편차)": round(std, 4)})
    single = pd.DataFrame(rows).sort_values("섞었을 때 Recall@10% 감소", ascending=False).reset_index(drop=True)
    single.index += 1
    print(f"\n[방법 1-2] 열 하나씩 섞었을 때 상위 15개 (각 {N_REPEAT_COL}번 평균)")
    print(single.head(15).to_string())

    # 방법 2: 가중치 (숫자 열만, 표준화되어 있어 크기 비교 가능)
    names = pipe.named_steps["전처리"].transform(X_valid.head(1)).columns   # 전처리 후 열 이름 (249개)
    coef = pd.Series(pipe.named_steps["모델"].coef_[0], index=names)
    numeric = coef[[n.startswith(("숫자__", "처음학년__", "주중수면__")) for n in coef.index]]
    numeric.index = [n.split("__", 1)[1] for n in numeric.index]
    top = numeric.reindex(numeric.abs().sort_values(ascending=False).index).head(15)
    print("\n[방법 2] 숫자 열 가중치 크기 상위 15개 (+ 값이 클수록 위험군 쪽 / - 값이 클수록 비위험군 쪽)")
    print(top.round(4).to_string())
