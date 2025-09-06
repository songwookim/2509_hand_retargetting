import csv
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

def load_csv_data(csv_file):
    """
    CSV 파일에서 각도 데이터를 로드합니다.
    """
    data = defaultdict(list)
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, value in row.items():
                if value == '':  # 빈 값은 None으로 처리
                    data[key].append(None)
                else:
                    try:
                        data[key].append(float(value))
                    except ValueError:
                        data[key].append(value)  # 시간 등 문자열
    return data

def plot_angles(data, save_path=None):
    """
    각도 데이터를 플롯합니다.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Hand Joint Angles Over Time', fontsize=16)

    # 시간 데이터
    time_data = data.get('t', [])
    if not time_data:
        print("시간 데이터가 없습니다.")
        return

    # 조인트 타입별 색상 (손가락과 무관하게 동일 색상 유지)
    joint_colors = {
        'CMC': '#e41a1c',  # red
        'MCP': '#377eb8',  # blue
        'PIP': '#4daf4a',  # green
        'DIP': '#984ea3',  # purple
        'IP':  '#ff7f00',  # orange
    }

    # 각 손가락의 조인트 플롯
    for i, finger in enumerate(['THUMB', 'INDEX', 'MIDDLE']):
        ax = axes[i]
        ax.set_title(f'{finger} Finger Joint Angles')
        ax.set_ylabel('Angle (degrees)')
        ax.grid(True, alpha=0.3)

        # 해당 손가락의 모든 조인트 찾기
        joints = [key for key in data.keys() if key.startswith(f'{finger}_') and not key.endswith('_tipm')]

        # 범례가 너무 많아지지 않도록 RAW만 레이블 표기, BEND는 동일 색상 파선으로 표시
        for joint in joints:
            parts = joint.split('_')
            # 예상 키: FINGER_JOINT_MEASURE (e.g., THUMB_MCP_RAW)
            joint_type = parts[1] if len(parts) > 1 else joint
            measure = parts[2] if len(parts) > 2 else ''
            angles = data[joint]
            # None 값 제거
            valid = [(t, a) for t, a in zip(time_data, angles) if a is not None]
            if not valid:
                continue
            valid_times, valid_angles = zip(*valid)

            color = joint_colors.get(joint_type, 'black')
            linestyle = '-' if measure == 'RAW' else '--'
            alpha = 0.9 if measure == 'RAW' else 0.6
            label = f"{joint_type} (raw)" if measure == 'RAW' else None

            ax.plot(valid_times, valid_angles, label=label, color=color, linestyle=linestyle, linewidth=1.5, alpha=alpha)

        ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (seconds)')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"플롯이 {save_path}에 저장되었습니다.")
    else:
        plt.show()

def plot_individual_joints(data, save_path=None):
    """
    각 조인트를 개별적으로 플롯합니다.
    """
    # 모든 조인트 찾기
    joints = [key for key in data.keys() if '_' in key and not key.startswith('t') and not key.endswith('_tipm')]

    n_joints = len(joints)
    if n_joints == 0:
        print("플롯할 조인트가 없습니다.")
        return

    cols = 3
    rows = (n_joints + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows), sharex=True)
    fig.suptitle('Individual Joint Angles Over Time', fontsize=16)

    if rows == 1:
        axes = [axes]

    time_data = data.get('t', [])

    for i, joint in enumerate(joints):
        row = i // cols
        col = i % cols
        ax = axes[row][col]

        ax.set_title(joint)
        ax.set_ylabel('Angle (degrees)')
        ax.grid(True, alpha=0.3)

        angles = data[joint]
        # None 값 제거
        valid_times = [t for t, a in zip(time_data, angles) if a is not None]
        valid_angles = [a for a in angles if a is not None]

        if valid_angles:
            ax.plot(valid_times, valid_angles, linewidth=1.5)

    # 빈 서브플롯 제거
    for i in range(n_joints, rows * cols):
        row = i // cols
        col = i % cols
        fig.delaxes(axes[row][col])

    axes[-1][0].set_xlabel('Time (seconds)')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"개별 플롯이 {save_path}에 저장되었습니다.")
    else:
        plt.show()

def main():
    # CSV 파일 경로 (기본값: angles_log.csv)
    csv_file = 'angles_log.csv'

    # 데이터 로드
    print(f"{csv_file}에서 데이터를 로드 중...")
    data = load_csv_data(csv_file)

    if not data:
        print("데이터를 로드할 수 없습니다.")
        return

    print("데이터 로드 완료.")
    print(f"총 샘플 수: {len(data.get('t', []))}")

    # 손가락별 요약 플롯
    print("손가락별 요약 플롯 생성 중...")
    plot_angles(data, save_path='angles_summary.png')

    # 개별 조인트 플롯
    print("개별 조인트 플롯 생성 중...")
    plot_individual_joints(data, save_path='angles_individual.png')

    # 화면에 표시 (저장하지 않음)
    print("화면에 플롯 표시 중...")
    plot_angles(data)

if __name__ == "__main__":
    main()
