"""
hand_utils.py
=============
RealSense 카메라 + MediaPipe 손 추적 + MuJoCo DClaw 제어에 필요한
공통 유틸리티 함수 및 상수를 모아둔 모듈.

run_three_finger.py / run_two_finger.py 에서 import 하여 사용.
"""

import cv2
import math
import numpy as np
import sys
import time

# ──────────────────────────────────────────────
# 선택적 외부 라이브러리 임포트
# ──────────────────────────────────────────────
try:
    import mediapipe as mp
    mediapipe_available = True
except ImportError:
    mp = None
    mediapipe_available = False
    print("[WARN] mediapipe 미설치 — 손 추적 비활성화")

try:
    import pyrealsense2 as rs
    realsense_available = True
except ImportError:
    rs = None
    realsense_available = False
    print("[WARN] pyrealsense2 미설치 — RealSense 비활성화")

try:
    import mujoco as mj
    import mujoco.viewer as mjv
    mujoco_available = True
except ImportError:
    mj = None
    mjv = None
    mujoco_available = False
    print("[WARN] mujoco 미설치 — 시뮬레이션 비활성화")


# ──────────────────────────────────────────────
# MediaPipe 손 연결 구조
# ──────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),   # 손목 → 손가락 시작
    (1, 2), (2, 3), (3, 4),                       # 엄지
    (5, 6), (6, 7), (7, 8),                       # 검지
    (9, 10), (10, 11), (11, 12),                  # 중지
    (13, 14), (14, 15), (15, 16),                 # 약지
    (17, 18), (18, 19), (19, 20),                 # 소지
    (5, 9), (9, 13), (13, 17),                    # 손바닥
]

# 관절 인덱스 정의 (MediaPipe landmark id 기준)
FINGER_JOINTS = {
    "THUMB":  [(0, 1, 2, "CMC"), (1, 2, 3, "MCP"), (2, 3, 4, "IP")],
    "INDEX":  [(0, 5, 6, "MCP"), (5, 6, 7, "PIP"), (6, 7, 8, "DIP")],
    "MIDDLE": [(0, 9, 10, "MCP"), (9, 10, 11, "PIP"), (10, 11, 12, "DIP")],
    "RING":   [(0, 13, 14, "MCP"), (13, 14, 15, "PIP"), (14, 15, 16, "DIP")],
    "PINKY":  [(0, 17, 18, "MCP"), (17, 18, 19, "PIP"), (18, 19, 20, "DIP")],
}


# ══════════════════════════════════════════════
# 각도 계산
# ══════════════════════════════════════════════

def angle_2d(a, b, c):
    """2D 관절 각도 ∠ABC (B 꼭짓점), 0~360° 반환.

    교차곱 부호로 방향성 보존 → atan2(cross, dot).
    """
    if a is None or b is None or c is None:
        return None
    a, b, c = a.astype(float), b.astype(float), c.astype(float)
    ba = a - b
    bc = c - b
    nba, nbc = np.linalg.norm(ba), np.linalg.norm(bc)
    if nba == 0 or nbc == 0:
        return None
    ba_n, bc_n = ba / nba, bc / nbc
    dot = float(np.clip(np.dot(ba_n, bc_n), -1.0, 1.0))
    cross_z = float(ba_n[0] * bc_n[1] - ba_n[1] * bc_n[0])
    deg = math.degrees(math.atan2(cross_z, dot))
    return deg + 360.0 if deg < 0 else deg


def angle_3d_with_depth(pix_a, pix_b, pix_c, depth_img, depth_scale, intr):
    """깊이 정보를 활용한 보정 각도 계산.

    깊이 차이에 비례한 보정 팩터를 2D 각도에 곱한다.
    깊이 없으면 None 반환(호출측에서 2D fallback).
    """
    if pix_a is None or pix_b is None or pix_c is None:
        return None
    if depth_scale is None or intr is None:
        return None
    try:
        def _depth_at(px):
            x, y = px
            if 0 <= x < depth_img.shape[1] and 0 <= y < depth_img.shape[0]:
                d = depth_img[y, x] * depth_scale * 1000  # mm
                return d if d > 0 else None
            return None

        da, db, dc = _depth_at(pix_a), _depth_at(pix_b), _depth_at(pix_c)
        if None in (da, db, dc):
            return None
        a2d = angle_2d(np.array(pix_a), np.array(pix_b), np.array(pix_c))
        if a2d is None:
            return None
        avg_diff = (abs(da - db) + abs(dc - db)) / 2.0
        corrected = a2d * (1.0 + avg_diff / 500.0)
        return min(corrected, 240.0)
    except Exception:
        return None


def compute_joint_angle(pix, i, j, k, depth_img, depth_scale, intr):
    """관절 (i,j,k) 각도를 계산. 3D 보정 실패 시 2D fallback."""
    ang = angle_3d_with_depth(pix[i], pix[j], pix[k], depth_img, depth_scale, intr)
    if ang is None:
        ang = angle_2d(np.array(pix[i]), np.array(pix[j]), np.array(pix[k]))
    return ang


def flex_from_raw(raw_angle):
    """원각(0~360) → 굴곡도(0~180). 펴짐=180°, 과신전(>180)→0."""
    if raw_angle is None:
        return None
    return 0.0 if raw_angle >= 180 else 180.0 - raw_angle


# ══════════════════════════════════════════════
# 엄지 보완각 변환
# ══════════════════════════════════════════════

def apply_complement_transform(finger, angle, complement_enabled):
    """보완각 변환: 엄지에만 360-angle 적용."""
    if angle is None:
        return None
    if complement_enabled and angle > 0 and finger == "THUMB":
        return 360.0 - angle
    return angle


# ══════════════════════════════════════════════
# DClaw 각도→qpos 매핑
# ══════════════════════════════════════════════

def map_angle_to_qpos(
    finger, joint, raw_angle, *,
    joint_orientation, global_sign=-1, gain=0.5,
    clamp_min=-1.57, clamp_max=1.57, clamp_enabled=True,
):
    """사람 관절 각도(0~360) → DClaw qpos(rad).

    180°를 중심으로 -180~+180 도 변환 후 라디안 환산.
    """
    if raw_angle is None:
        return 0.0
    raw_c = min(max(raw_angle, 0.0), 360.0)
    order = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
    try:
        jidx = order.index(joint)
    except ValueError:
        jidx = 0
    orientations = joint_orientation.get(finger, [1, 1, 1])
    sdir = orientations[jidx] if jidx < len(orientations) else 1

    deg = raw_c - 180.0
    qpos = math.radians(deg) * sdir * global_sign * gain
    if clamp_enabled:
        qpos = max(clamp_min, min(clamp_max, qpos))
    return qpos


def apply_smoothing(target, prev, alpha=0.5, step_max=0.05,
                    clamp_min=-1.57, clamp_max=1.57, clamp_enabled=True):
    """지수평활 + 프레임당 변화량 제한 + 범위 클램프."""
    smoothed = (1.0 - alpha) * prev + alpha * target
    step = smoothed - prev
    if step > step_max:
        smoothed = prev + step_max
    elif step < -step_max:
        smoothed = prev - step_max
    if clamp_enabled:
        smoothed = max(clamp_min, min(clamp_max, smoothed))
    return smoothed


# ══════════════════════════════════════════════
# MuJoCo DClaw 초기화
# ══════════════════════════════════════════════

def init_mujoco(model_path):
    """MuJoCo 모델 로드 + 뷰어 시작. (model, data, viewer) 반환."""
    if mj is None or mjv is None:
        print("[MuJoCo] mujoco 라이브러리 미설치")
        return None, None, None
    try:
        model = mj.MjModel.from_xml_path(model_path)
        data = mj.MjData(model)
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, cam)
        cam.distance = 1.0
        viewer = mjv.launch_passive(model, data,
                                    show_left_ui=False, show_right_ui=False)
        print("[MuJoCo] DClaw 시뮬레이션 초기화 완료")
        return model, data, viewer
    except Exception as e:
        print(f"[MuJoCo] 초기화 실패: {e}")
        return None, None, None


# ══════════════════════════════════════════════
# RealSense 유틸리티
# ══════════════════════════════════════════════

def list_realsense_devices():
    """연결된 RealSense 디바이스 [(serial, name), ...] 반환."""
    ctx = rs.context()
    result = []
    for dev in ctx.query_devices():
        try:
            sn = dev.get_info(rs.camera_info.serial_number)
            name = dev.get_info(rs.camera_info.name)
        except Exception:
            sn, name = "unknown", "unknown"
        result.append((sn, name))
    return result


def open_realsense(width=640, height=480, fps=30, serial=None,
                   auto_free=False, retry=3, retry_delay=0.8, want_depth=True):
    """RealSense 파이프라인을 연다.

    Returns:
        (pipeline, serial, align, depth_scale, intrinsics, profile)
    """
    devs = list_realsense_devices()
    if not devs:
        raise RuntimeError("연결된 RealSense 디바이스가 없습니다.")

    if serial:
        candidates = [serial]
    elif auto_free:
        candidates = [sn for sn, _ in devs]
    else:
        if sys.stdin.isatty():
            print("[INFO] RealSense 디바이스를 선택하세요:")
            for idx, (sn, name) in enumerate(devs):
                print(f"  [{idx}] serial={sn}  name={name}")
            while True:
                sel = input("번호 입력 (Enter=0): ").strip()
                if sel == "":
                    choice = 0
                    break
                if sel.isdigit() and 0 <= int(sel) < len(devs):
                    choice = int(sel)
                    break
                print("  잘못된 입력입니다.")
            candidates = [devs[choice][0]]
        else:
            candidates = [devs[0][0]]

    last_err = None
    for sn in candidates:
        for attempt in range(1, retry + 1):
            pipe = rs.pipeline()
            cfg = rs.config()
            try:
                cfg.enable_device(sn)
                if want_depth:
                    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
                cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
                profile = pipe.start(cfg)
                align = rs.align(rs.stream.color) if want_depth else None
                depth_scale = None
                if want_depth:
                    try:
                        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
                    except Exception:
                        pass
                intr = None
                try:
                    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                except Exception:
                    pass
                print(f"[INFO] RealSense 열기 성공 serial={sn}")
                return pipe, sn, align, depth_scale, intr, profile
            except Exception as e:
                last_err = e
                try:
                    pipe.stop()
                except Exception:
                    pass
                if attempt < retry:
                    time.sleep(retry_delay)

    raise RuntimeError("RealSense 디바이스 열기 실패") from last_err


def init_mediapipe_hands(max_hands=1, det_conf=0.6, track_conf=0.6):
    """MediaPipe Hands 초기화. hands 객체 반환."""
    if not mediapipe_available:
        raise RuntimeError("mediapipe 미설치")
    mp_hands = mp.solutions.hands
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=max_hands,
        min_detection_confidence=det_conf,
        min_tracking_confidence=track_conf,
    )


# ══════════════════════════════════════════════
# OpenCV 시각화 헬퍼
# ══════════════════════════════════════════════

def draw_text(img, text, x, y, color=(0, 255, 0)):
    """이미지에 텍스트 표시."""
    cv2.putText(img, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_landmarks(img, pix, visible_idx, connections):
    """랜드마크 점 + 연결선 그리기."""
    for i in visible_idx:
        cv2.circle(img, pix[i], 3, (0, 255, 0), -1)
    for a, b in connections:
        cv2.line(img, pix[a], pix[b], (0, 255, 0), 1)


def draw_label_near(img, pix, idx, text, dy=-8, dx=6, color=(255, 255, 255)):
    """랜드마크 옆에 라벨 표시 (그림자 포함)."""
    u, v = pix[idx]
    pos = (u + dx, v + dy)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_angle_arc(img, pix, i, j, k, measured_angle,
                   radius=30, color=(0, 255, 255), thickness=2, fill_alpha=0.25):
    """관절 각도를 부채꼴(호)로 시각화."""
    if measured_angle is None:
        return
    center = pix[j]
    p_i, p_j, p_k = (np.array(pix[n], dtype=float) for n in (i, j, k))
    v1, v2 = p_i - p_j, p_k - p_j
    if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
        return

    a1 = math.degrees(math.atan2(*(v1 / np.linalg.norm(v1))[::-1])) % 360
    a2 = math.degrees(math.atan2(*(v2 / np.linalg.norm(v2))[::-1])) % 360

    raw_diff = (a2 - a1) % 360 or 360
    if raw_diff > 180:
        small_arc, small_from, small_to = 360 - raw_diff, a2, a1
    else:
        small_arc, small_from, small_to = raw_diff, a1, a2

    use_large = measured_angle > small_arc + 1.0 and measured_angle > 180
    if use_large:
        arc_len = 360 - small_arc
        start_angle = small_to % 360
    else:
        arc_len = small_arc
        start_angle = small_from % 360

    # 호 포인트 샘플링
    steps = max(8, int(arc_len / 6))
    angs = np.linspace(start_angle, start_angle + arc_len, steps)
    arc_pts = np.array([
        [int(center[0] + radius * math.cos(math.radians(a % 360))),
         int(center[1] + radius * math.sin(math.radians(a % 360)))]
        for a in angs
    ], dtype=np.int32)

    for idx in range(1, len(arc_pts)):
        cv2.line(img, tuple(arc_pts[idx - 1]), tuple(arc_pts[idx]), color, thickness)

    if arc_len > 5 and fill_alpha > 0:
        poly = np.vstack([center, arc_pts])
        overlay = img.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, fill_alpha, img, 1 - fill_alpha, 0, img)
