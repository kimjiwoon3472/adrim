# 탐색 그래프 2개를 그려서 graphs 폴더에 PNG로 저장하는 코드입니다.
#
# 실행 방법 (ADRIM 폴더에서, split_data.py 를 먼저 실행한 뒤):
#   python3 graphs/eda_graphs.py
#
# 입력: data/train.csv   ← Train 데이터만 사용합니다! (Valid·Test는 보지 않음)
# 출력: graphs/eda1_target_ratio.png   (그래프 1: 정답 비율)
#       graphs/eda2_stress_vs_risk.png (그래프 2: 스트레스 수준별 위험군 비율)
#
# 그림에는 학생 개개인의 응답이 아니라 '비율'만 들어가므로 GitHub에 올려도 됩니다.

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 그림 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

# 이 파일은 graphs 폴더 안에 있으므로, 한 단계 위(ADRIM 폴더)를 기준으로 데이터를 찾습니다.
FIG_DIR = Path(__file__).parent          # ADRIM/graphs  (그림 저장 위치)
BASE = FIG_DIR.parent                    # ADRIM
TRAIN = BASE / "data" / "train.csv"

# 한글 글꼴: 맥(AppleGothic), 윈도우(Malgun Gothic), 그 밖(NanumGothic) 중 컴퓨터에 설치된 첫 번째 것을 사용
installed = {f.name for f in font_manager.fontManager.ttflist}
korean_font = next((f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"] if f in installed), "sans-serif")
plt.rcParams["font.family"] = korean_font
plt.rcParams["axes.unicode_minus"] = False

# 색: 위험군은 진한 주황, 비위험군은 회색 계열
RISK_COLOR = "#d9541e"
SAFE_COLOR = "#9aa5b1"

# ---------------------------------------------------------------
# 데이터 읽기 (Train만)
# ---------------------------------------------------------------
train = pd.read_csv(TRAIN, encoding="utf-8-sig", low_memory=False)
n_total = len(train)
is_risk = train["M_SAD"] == 2  # 2 = 최근 12개월 동안 슬프거나 절망감을 느낀 적 있음 (위험군)

# ---------------------------------------------------------------
# 그래프 1: 정답 비율 (위험군 vs 비위험군)
# ---------------------------------------------------------------
counts = [int((~is_risk).sum()), int(is_risk.sum())]
labels = ["비위험군\n(M_SAD = 1, 없다)", "위험군\n(M_SAD = 2, 있다)"]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(labels, counts, color=[SAFE_COLOR, RISK_COLOR], width=0.55)

# 막대 위에 '인원 (비율)' 적기
for bar, c in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, c, f"{c:,}명\n({c / n_total:.1%})",
            ha="center", va="bottom", fontsize=11)

ax.set_title(f"우울감 위험군 비율 (Train {n_total:,}명)", fontsize=14)
ax.set_ylabel("학생 수 (명)")
ax.set_ylim(0, max(counts) * 1.2)  # 막대 위 글자가 잘리지 않게 여유 공간
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(FIG_DIR / "eda1_target_ratio.png", dpi=150)
plt.close(fig)
print("저장: graphs/eda1_target_ratio.png")

# ---------------------------------------------------------------
# 그래프 2: 평상시 스트레스 수준(M_STR)별 위험군 비율
# ---------------------------------------------------------------
# M_STR 보기: 1 = 대단히 많이 느낀다 ... 5 = 전혀 느끼지 않는다
# 숫자가 작을수록 스트레스가 큽니다. 보기 쉽게 '스트레스가 적은 쪽 → 많은 쪽' 순서(5 → 1)로 그립니다.
STRESS_LABELS = {
    5: "전혀\n느끼지 않음",
    4: "별로\n느끼지 않음",
    3: "조금\n느낌",
    2: "많이\n느낌",
    1: "대단히\n많이 느낌",
}
order = [5, 4, 3, 2, 1]

group = train.groupby("M_STR")["M_SAD"]
risk_rate = group.apply(lambda s: (s == 2).mean()).reindex(order)  # 단계별 위험군 비율
group_size = group.size().reindex(order)                           # 단계별 학생 수
overall = is_risk.mean()                                           # 전체 위험군 비율

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar([STRESS_LABELS[k] for k in order], risk_rate * 100, color=RISK_COLOR, width=0.6)

# 막대 위에 '비율', 막대 아래쪽에 '그 단계 학생 수' 적기
for bar, rate, n in zip(bars, risk_rate, group_size):
    x = bar.get_x() + bar.get_width() / 2
    ax.text(x, rate * 100, f"{rate:.1%}", ha="center", va="bottom", fontsize=11)
    ax.text(x, 1, f"n={n:,}", ha="center", va="bottom", fontsize=9, color="white")

# 전체 평균 위험군 비율을 점선으로 표시 (막대가 이 선보다 높으면 평균보다 위험)
ax.axhline(overall * 100, color="gray", linestyle="--", linewidth=1)
ax.text(-0.45, overall * 100 + 1, f"전체 평균 {overall:.1%}",
        va="bottom", ha="left", fontsize=10, color="gray")

ax.set_title("평상시 스트레스 수준별 우울감 위험군 비율 (Train)", fontsize=14)
ax.set_xlabel("평상시 스트레스 (M_STR)   ← 적음 · 많음 →")
ax.set_ylabel("위험군 비율 (%)")
ax.set_ylim(0, 100)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(FIG_DIR / "eda2_stress_vs_risk.png", dpi=150)
plt.close(fig)
print("저장: graphs/eda2_stress_vs_risk.png")
