#!/usr/bin/env python3
"""
plot_angles.py
==============
angles_log.csv (run_*_finger.py 에서 생성)를 읽어
손가락별 관절 각도 변화를 시각화하는 유틸리티.

사용법:
  python plot_angles.py                      # 기본 angles_log.csv
  python plot_angles.py my_recording.csv     # 지정 파일
"""

import csv
import sys
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


def load_csv(csv_file):
    """CSV → {컬럼명: [값, ...]} dict 로드."""
    data = defaultdict(list)
    with open(csv_file, "r") as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                if value == "":
                    data[key].append(None)
                else:
                    try:
                        data[key].append(float(value))
                    except ValueError:
                        data[key].append(value)
    return data


# 조인트 타입별 색상
JOINT_COLORS = {
    "CMC": "#e41a1c",
    "MCP": "#377eb8",
    "PIP": "#4daf4a",
    "DIP": "#984ea3",
    "IP":  "#ff7f00",
}


def _detect_fingers(data):
    """CSV 컬럼에서 사용된 손가락 목록을 자동 감지."""
    fingers = []
    for name in ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY"):
        if any(k.startswith(f"{name}_") for k in data):
            fingers.append(name)
    return fingers


def plot_summary(data, save_path=None):
    """손가락별 관절 각도 요약 플롯."""
    time_data = data.get("t", [])
    if not time_data:
        print("시간 데이터가 없습니다.")
        return

    fingers = _detect_fingers(data)
    n = len(fingers)
    if n == 0:
        print("플롯할 손가락 데이터가 없습니다.")
        return

    fig, axes = plt.subplots(n, 1, figsize=(12, 3.5 * n), sharex=True)
    if n == 1:
        axes = [axes]
    fig.suptitle("Hand Joint Angles Over Time", fontsize=16)

    for i, finger in enumerate(fingers):
        ax = axes[i]
        ax.set_title(f"{finger}")
        ax.set_ylabel("Angle (°)")
        ax.grid(True, alpha=0.3)

        cols = [k for k in data if k.startswith(f"{finger}_")]
        for col in cols:
            parts = col.split("_")
            joint_type = parts[1] if len(parts) > 1 else col
            measure = parts[2] if len(parts) > 2 else ""
            valid = [(t, a) for t, a in zip(time_data, data[col]) if a is not None]
            if not valid:
                continue
            vt, va = zip(*valid)
            color = JOINT_COLORS.get(joint_type, "black")
            ls = "-" if measure == "RAW" else "--"
            label = f"{joint_type} ({measure.lower()})" if measure == "RAW" else None
            ax.plot(vt, va, label=label, color=color, linestyle=ls,
                    linewidth=1.5, alpha=0.9 if measure == "RAW" else 0.6)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"저장: {save_path}")
    else:
        plt.show()

def plot_individual(data, save_path=None):
    """각 조인트를 개별 서브플롯으로 표시."""
    cols = [k for k in data if "_" in k and k != "t"]
    if not cols:
        print("플롯할 조인트가 없습니다.")
        return

    time_data = data.get("t", [])
    ncols = 3
    nrows = (len(cols) + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows), sharex=True)
    if nrows == 1:
        axes = [axes]
    fig.suptitle("Individual Joint Angles", fontsize=16)

    for i, col in enumerate(cols):
        ax = axes[i // ncols][i % ncols]
        ax.set_title(col)
        ax.set_ylabel("Angle (°)")
        ax.grid(True, alpha=0.3)
        valid = [(t, a) for t, a in zip(time_data, data[col]) if a is not None]
        if valid:
            vt, va = zip(*valid)
            ax.plot(vt, va, linewidth=1.5)

    # 빈 서브플롯 제거
    for i in range(len(cols), nrows * ncols):
        fig.delaxes(axes[i // ncols][i % ncols])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"저장: {save_path}")
    else:
        plt.show()


def main():
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "angles_log.csv"
    print(f"로드: {csv_file}")
    data = load_csv(csv_file)
    if not data:
        print("데이터 없음")
        return
    print(f"샘플 수: {len(data.get('t', []))}")

    plot_summary(data, save_path="angles_summary.png")
    plot_individual(data, save_path="angles_individual.png")
    plot_summary(data)  # 화면 표시


if __name__ == "__main__":
    main()
