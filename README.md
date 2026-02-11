# RealSense Hand Retargeting → MuJoCo DClaw

Intel RealSense 깊이 카메라와 MediaPipe Hand Tracking으로 사람 손의 관절 각도를 실시간 측정하고,
이를 MuJoCo DClaw 로봇 핸드에 리타게팅(retargeting)하는 프로젝트.

## 개요

```
사람 손  →  RealSense D435  →  MediaPipe  →  각도 계산  →  MuJoCo DClaw qpos
        (RGB-D 영상)        (21 landmarks)  (2D/3D)       (시뮬레이션)
```

- **입력**: RealSense 카메라의 RGB + Depth 영상
- **추적**: MediaPipe Hands로 21개 손 랜드마크 검출
- **각도**: 2D 관절 각도 계산 + 깊이 기반 3D 보정
- **제어**: 관절 각도 → DClaw qpos 매핑 (스무딩·속도 제한·클램프 포함)
- **출력**: MuJoCo 뷰어에서 DClaw 실시간 구동

## 파일 구조

```
├── hand_utils.py              # 공통 유틸리티 (각도 계산, RealSense, 시각화, MuJoCo)
├── run_three_finger.py        # 3핑거 모드 (엄지·검지·중지)
├── run_two_finger.py          # 2핑거 모드 (엄지·검지 → 2핑거 DClaw)
├── plot_angles.py             # CSV 각도 로그 시각화
├── .gitignore
└── universal_robots_ur5e_with_dclaw/   # MuJoCo 모델 (MJCF)
    ├── dclaw/                          # 3핑거 DClaw 모델
    ├── dclaw_two_finger/               # 2핑거 DClaw 모델
    ├── dclaw_motor/                    # 모터 포함 DClaw
    ├── dclaw_x2/                       # 2배 DClaw
    ├── meshes/                         # 공유 메쉬
    └── scenes/                         # 기본 장면
```

## 의존성

```bash
pip install opencv-python mediapipe pyrealsense2 mujoco numpy matplotlib
```

| 패키지 | 용도 |
|--------|------|
| `pyrealsense2` | Intel RealSense 카메라 입력 |
| `mediapipe` | 손 랜드마크 검출 |
| `mujoco` | DClaw 물리 시뮬레이션 |
| `opencv-python` | 영상 처리 및 시각화 |
| `matplotlib` | 각도 로그 플롯 |

## 실행

### 3핑거 모드 (엄지·검지·중지)
```bash
python run_three_finger.py
```

### 2핑거 모드 (엄지·검지)
```bash
python run_two_finger.py
```
> 2핑거 모드에서는 검지(INDEX) 각도가 중지 하드웨어 조인트(MFJ20~22)로 투영됩니다.

### 각도 로그 시각화
```bash
# 실행 중 's' 키를 눌러 CSV 로깅 시작/중지
python plot_angles.py                    # 기본: angles_log.csv
python plot_angles.py my_recording.csv   # 지정 파일
```

## 키 바인딩 (실행 중)

| 키 | 동작 |
|----|------|
| `q` | 종료 |
| `s` | CSV 로깅 시작/중지 (`angles_log.csv`) |
| `r` | 엄지 보완각(360°-θ) 시각화 토글 |
| `c` | 현재 손 자세를 qpos=0 기준으로 캘리브레이션 |
| `j` | 선택된 DClaw 조인트 qpos 출력 |
| `k` | 전체 MuJoCo 조인트 qpos 출력 |
| `t` | 엄지 조인트 부호 패턴 순환 |
| `x` | 전체 qpos 부호(방향) 반전 |
| `g` | qpos 게인 순환 (0.25 → 0.5 → 0.75 → 1.0) |

## 제어 파라미터

스크립트 상단에서 조절 가능:

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `QPOS_GAIN` | 0.5 | 각도→qpos 스케일 (0.1~1.0) |
| `QPOS_SMOOTH_ALPHA` | 0.5 | 지수평활 계수 (0=느림, 1=즉각) |
| `QPOS_STEP_MAX` | 0.05 rad | 프레임당 최대 변화량 |
| `CLAMP_MIN/MAX` | ±1.57 rad | qpos 범위 제한 |
| `GLOBAL_QPOS_SIGN` | -1 | 전체 방향 반전 |
