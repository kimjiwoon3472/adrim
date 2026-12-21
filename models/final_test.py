# 5차시 최종 판정: 최종 모델(로지스틱 회귀)을 Test 로 딱 한 번 채점합니다.
#
# 실행 방법 (ADRIM 폴더에서):
#   python3 models/final_test.py
#
# 입력: data/train.csv (학습용), data/valid.csv (비교용), data/test.csv (최종 채점용)
# 출력: docs/scoreboard.csv 에 Test 결과 한 줄 추가, graphs/confusion_matrix_test.png (혼동행렬)
#
# [중요] Test 는 '처음 보는 학생들'을 대신하는 데이터라서, 이 결과를 보고 모델이나 설정을 바꾸지 않습니다.
#        모델 설정은 3차시 compare_models.py 와 똑같습니다.
#
# [혼동행렬이란?]
#   상위 10%(상담 명단)에 들어간 학생을 '위험군이라고 예측', 나머지를 '비위험군이라고 예측'으로 보고
#   실제 정답과 비교해 4칸(맞게 찾음 / 놓침 / 잘못 뽑음 / 맞게 제외)으로 나눈 표입니다.

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE / "preprocessing"))
sys.path.insert(0, str(BASE / "models"))
from pipeline import build_preprocessor, load_xy          # noqa: E402
from compare_models import RANDOM_STATE, TOP_RATIO, recall_at_top   # noqa: E402

installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"] if f in installed), "sans-serif")
plt.rcParams["axes.unicode_minus"] = False


def top_picked(score):
    """recall_at_top 과 똑같은 방법(점수 높은 순, 동점은 무작위)으로 상위 10% 학생을 1, 나머지를 0으로 표시합니다."""
    n_pick = int(np.ceil(len(score) * TOP_RATIO))
    tie_break = np.random.default_rng(RANDOM_STATE).random(len(score))
    order = np.lexsort((tie_break, -np.asarray(score, dtype=float)))
    picked = np.zeros(len(score), dtype=int)
    picked[order[:n_pick]] = 1
    return picked


if __name__ == "__main__":
    X_train, y_train = load_xy(BASE / "data" / "train.csv")
    X_valid, y_valid = load_xy(BASE / "data" / "valid.csv")
    X_test, y_test = load_xy(BASE / "data" / "test.csv")       # Test 는 여기서 한 번만 읽음

    pipe = Pipeline([
        ("전처리", build_preprocessor(X_train.columns)),          # 기준값은 Train 에서만 구함
        ("모델", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)

    valid = recall_at_top(y_valid, pipe.predict_proba(X_valid)[:, 1])
    test_score = pipe.predict_proba(X_test)[:, 1]
    test = recall_at_top(y_test, test_score)

    print(f"Test {len(y_test):,}명, 위험군 {y_test.sum():,}명 ({y_test.mean():.1%})\n")
    print(f"{'':8}{'Recall@10%':>12}{'Precision@10%':>15}{'찾은 위험군':>12}")
    for name, r in [("Valid", valid), ("Test", test)]:
        print(f"{name:8}{r['Recall@10%']:>12.4f}{r['Precision@10%']:>15.4f}{r['찾은위험군']:>8} / {r['전체위험군']}")
    print(f"\nTest 최대 가능 Recall@10%: {test['상담인원']} ÷ {test['전체위험군']} = {test['상담인원'] / test['전체위험군']:.4f}")

    # 혼동행렬 (행: 실제, 열: 예측)
    cm = confusion_matrix(y_test, top_picked(test_score), labels=[1, 0])
    print("\n혼동행렬 (행: 실제 위험군/비위험군, 열: 상담 명단 들어감/안 들어감)")
    print(cm)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(cm, cmap="Blues")
    names = [["맞게 찾음", "놓침"], ["잘못 뽑음", "맞게 제외"]]
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]:,}명", ha="center", va="center", fontsize=13, color=color)
    ax.set_xticks([0, 1], ["상담 명단 (상위 10%)", "명단 밖"])
    ax.set_yticks([0, 1], ["실제 위험군", "실제 비위험군"])
    ax.set_xlabel("모델의 판단")
    ax.set_ylabel("실제 정답")
    ax.set_title(f"최종 모델(로지스틱 회귀) Test 혼동행렬\nRecall@10% {test['Recall@10%']:.4f} · Precision@10% {test['Precision@10%']:.4f}")
    fig.tight_layout()
    out = BASE / "graphs" / "confusion_matrix_test.png"
    fig.savefig(out, dpi=150)
    print(f"\n그래프 저장: {out}")

    # scoreboard.csv 에 Test 결과 한 줄 추가 (Valid 줄들은 그대로 둠)
    board_path = BASE / "docs" / "scoreboard.csv"
    board = pd.read_csv(board_path, encoding="utf-8-sig")
    board = board[board["채점 데이터"] != "Test"]               # 다시 실행해도 Test 줄이 겹치지 않게
    row = {"순위": "최종", "이름": "로지스틱 회귀", "구분": "최종 모델",
           "Recall@10%": round(test["Recall@10%"], 4), "Precision@10%": round(test["Precision@10%"], 4),
           "상담인원": test["상담인원"], "찾은위험군": test["찾은위험군"], "전체위험군": test["전체위험군"],
           "채점 데이터": "Test", "실행 시각": datetime.now().strftime("%Y-%m-%d %H:%M")}
    board = pd.concat([board, pd.DataFrame([row])], ignore_index=True)
    board.to_csv(board_path, index=False, encoding="utf-8-sig")
    print(f"저장: {board_path}")
