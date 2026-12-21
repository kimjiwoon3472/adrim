# 4차시 과적합 실험: 결정 트리의 깊이(max_depth)를 바꿔가며 Train 과 Valid 점수를 나란히 비교합니다.
#
# 실행 방법 (ADRIM 폴더에서):
#   python3 models/overfit_tree_depth.py
#
# 입력: data/train.csv (학습용), data/valid.csv (채점용)
# 출력: graphs/overfit_tree_depth.png (과적합 그래프)
#
# [무엇을 보나요?]
#   트리가 깊을수록 질문을 더 많이 이어서 할 수 있어, Train 학생 한 명 한 명에 맞춘 규칙을 만들 수 있습니다.
#   - Train 점수: 깊을수록 계속 올라감 (외우는 중)
#   - Valid 점수: 어느 깊이까지는 같이 오르다가, 그 뒤로는 떨어지거나 멈춤 → 그때부터가 과적합
#   두 점수 모두 3차시와 같은 Recall@10% 로 잽니다.
#
# ※ test.csv 는 읽지 않습니다.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE / "preprocessing"))
sys.path.insert(0, str(BASE / "models"))
from pipeline import build_preprocessor, load_xy          # noqa: E402  (2차시 전처리기)
from compare_models import RANDOM_STATE, recall_at_top     # noqa: E402  (3차시와 같은 채점 방법)

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, None]   # None = 깊이 제한 없음 (3차시 설정)
OUT = BASE / "graphs" / "overfit_tree_depth.png"

# 한글 글꼴: 컴퓨터에 설치된 첫 번째 것을 사용 (eda_graphs.py 와 같은 방식)
installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"] if f in installed), "sans-serif")
plt.rcParams["axes.unicode_minus"] = False

if __name__ == "__main__":
    X_train, y_train = load_xy(BASE / "data" / "train.csv")
    X_valid, y_valid = load_xy(BASE / "data" / "valid.csv")

    rows = []
    for depth in DEPTHS:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        pipe = Pipeline([("전처리", build_preprocessor(X_train.columns)), ("모델", tree)])
        pipe.fit(X_train, y_train)                                   # Train 으로만 학습
        train_score = recall_at_top(y_train, pipe.predict_proba(X_train)[:, 1])["Recall@10%"]
        valid_score = recall_at_top(y_valid, pipe.predict_proba(X_valid)[:, 1])["Recall@10%"]
        rows.append({
            "깊이": "제한 없음" if depth is None else depth,
            "실제 깊이": tree.get_depth(),
            "Train Recall@10%": round(train_score, 4),
            "Valid Recall@10%": round(valid_score, 4),
            "차이(Train-Valid)": round(train_score - valid_score, 4),
        })

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    best = table.loc[table["Valid Recall@10%"].idxmax()]
    print(f"\nValid 가 가장 높은 깊이: {best['깊이']} (Valid {best['Valid Recall@10%']:.4f})")

    # 그래프: 가로축은 깊이(같은 간격), 세로축은 Recall@10%
    labels = [str(d) for d in table["깊이"]]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, table["Train Recall@10%"], marker="o", color="#4c78a8", label="Train")
    ax.plot(x, table["Valid Recall@10%"], marker="o", color="#d9541e", label="Valid")
    best_i = int(table["Valid Recall@10%"].idxmax())
    ax.axvline(best_i, color="gray", linestyle=":", linewidth=1)
    ax.annotate(f"Valid 최고\n깊이 {labels[best_i]}: {table['Valid Recall@10%'][best_i]:.3f}",
                xy=(best_i, table["Valid Recall@10%"][best_i]), xytext=(best_i + 0.4, 0.17), fontsize=10)
    ax.axhline(0.39, color="#4c78a8", linestyle="--", linewidth=0.8)
    ax.text(len(labels) - 1, 0.41, "완벽하게 맞힐 때 약 0.39", ha="right", fontsize=9, color="#4c78a8")
    ax.axhline(0.10, color="gray", linestyle="--", linewidth=0.8)
    ax.text(len(labels) - 1, 0.105, "무작위 약 0.10", ha="right", fontsize=9, color="gray")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("결정 트리 깊이 (max_depth)")
    ax.set_ylabel("Recall@10%")
    ax.set_ylim(0, 0.45)
    ax.set_title("결정 트리 깊이에 따른 Train·Valid 점수 (과적합 실험)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"그래프 저장: {OUT}")
