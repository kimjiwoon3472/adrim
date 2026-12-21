# 5차시 보고서용: 순위표에 F1과 AUC를 더하고, 순위표 막대그래프를 그립니다.
#
# 실행 방법 (ADRIM 폴더에서, compare_models.py 와 final_test.py 를 실행한 뒤):
#   python3 models/report_table.py
#
# 입력: data/train.csv (학습용), data/valid.csv (채점용), docs/scoreboard.csv
# 출력: docs/scoreboard.csv 에 'F1@10%', 'AUC' 열 추가, graphs/scoreboard_bar.png (순위표 막대그래프)
#
# ※ test.csv 는 읽지 않습니다. (Test 줄의 AUC 는 비워 둠, F1 은 이미 구한 정밀도·재현율로 계산)
#
# [F1@10% 란?]
#   상위 10%(상담 명단)를 '위험군이라고 예측'으로 볼 때, 정밀도와 재현율의 조화평균입니다.
#   F1 = 2 × 정밀도 × 재현율 ÷ (정밀도 + 재현율)
# [AUC 란?]
#   위험군 학생 한 명과 비위험군 학생 한 명을 무작위로 뽑았을 때, 위험군 학생의 점수가 더 높을 확률입니다.
#   0.5 이면 무작위와 같고, 1 이면 완벽합니다. 상위 10%뿐 아니라 줄 세우기 전체가 얼마나 좋은지를 봅니다.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE / "preprocessing"))
sys.path.insert(0, str(BASE / "models"))
from pipeline import build_preprocessor, load_xy                                   # noqa: E402
from compare_models import RANDOM_STATE, human_rule_score, make_models               # noqa: E402

installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"] if f in installed), "sans-serif")
plt.rcParams["axes.unicode_minus"] = False


def f1(p, r):
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


if __name__ == "__main__":
    X_train, y_train = load_xy(BASE / "data" / "train.csv")
    X_valid, y_valid = load_xy(BASE / "data" / "valid.csv")

    # compare_models.py 와 똑같은 방법으로 점수를 다시 만듦
    scores = {
        "무작위": np.random.default_rng(RANDOM_STATE).random(len(X_valid)),
        "사람 규칙": human_rule_score(X_valid).to_numpy(),
    }
    for name, model in make_models().items():
        pipe = Pipeline([("전처리", build_preprocessor(X_train.columns)), ("모델", model)]).fit(X_train, y_train)
        scores[name] = pipe.predict_proba(X_valid)[:, 1]

    board_path = BASE / "docs" / "scoreboard.csv"
    board = pd.read_csv(board_path, encoding="utf-8-sig")
    board["F1@10%"] = [round(f1(p, r), 4) for p, r in zip(board["Precision@10%"], board["Recall@10%"])]
    board["AUC"] = [round(roc_auc_score(y_valid, scores[n]), 4) if d == "Valid" else np.nan
                    for n, d in zip(board["이름"], board["채점 데이터"])]
    cols = [c for c in board.columns if c not in ("F1@10%", "AUC", "채점 데이터", "실행 시각")]
    board = board[cols + ["F1@10%", "AUC", "채점 데이터", "실행 시각"]]
    board.to_csv(board_path, index=False, encoding="utf-8-sig")
    print(board.drop(columns=["실행 시각"]).to_string(index=False))
    print(f"\n저장: {board_path}")

    # 순위표 막대그래프 (Valid 7줄, Recall@10% 순)
    valid = board[board["채점 데이터"] == "Valid"].sort_values("Recall@10%")
    colors = ["#c0c0c0" if g.startswith("기준선") else "#4c78a8" for g in valid["구분"]]
    colors[-1] = "#e45756"   # 1위
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(valid["이름"], valid["Recall@10%"], color=colors)
    for b, v, n in zip(bars, valid["Recall@10%"], valid["찾은위험군"]):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f} ({n}명)", va="center", fontsize=10)
    ax.axvline(0.3907, color="gray", ls="--", lw=1)
    ax.text(0.3907, -0.75, " 최대 0.39", color="gray", fontsize=9, va="bottom")
    ax.set_xlim(0, 0.45)
    ax.set_xlabel("Valid Recall@10% (상위 10% 813명 중 찾은 위험군 ÷ 전체 위험군 2,081명)")
    ax.set_title("기준선 2개와 모델 5개 순위표 (Valid)\n회색: 기준선, 빨강: 1위(최종 모델)")
    fig.tight_layout()
    out = BASE / "graphs" / "scoreboard_bar.png"
    fig.savefig(out, dpi=150)
    print(f"그래프 저장: {out}")
