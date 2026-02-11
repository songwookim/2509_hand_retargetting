#!/usr/bin/env python3
"""
run_two_finger.py
=================
RealSense + MediaPipe 손 추적 → MuJoCo DClaw 2핑거(엄지·검지) 리타게팅.

검지(INDEX) 각도를 중지 하드웨어 조인트(MFJ20~22)에 투영하여
2핑거 DClaw로 동작시킨다.

키 바인딩:
  q - 종료
  s - CSV 로깅 시작/중지
  r - 엄지 보완각(360-angle) 시각화 토글
  c - 현재 손 자세를 qpos=0 기준으로 설정
  j - 선택 DClaw 조인트 qpos 출력
  k - 전체 MuJoCo 조인트 qpos 출력
  t - 엄지 조인트 부호 패턴 순환
  x - 전체 qpos 부호 반전
  g - qpos 게인 순환 (0.25→0.5→0.75→1.0)
"""

import os
import sys
import csv
import time
import math
import cv2
import numpy as np

from hand_utils import (
    realsense_available, mediapipe_available, mujoco_available,
    mj,
    HAND_CONNECTIONS, FINGER_JOINTS,
    angle_2d, compute_joint_angle, flex_from_raw,
    apply_complement_transform, map_angle_to_qpos, apply_smoothing,
    init_mujoco, open_realsense, init_mediapipe_hands,
    draw_text, draw_landmarks, draw_label_near, draw_angle_arc,
)

# ── 필수 라이브러리 확인 ──
if not realsense_available or not mediapipe_available:
    print("[ERROR] pyrealsense2 및 mediapipe 가 필요합니다.")
    sys.exit(1)

# ── Headless 감지 ──
HEADLESS = not os.environ.get("DISPLAY")
_window_disabled = False


def safe_imshow(win, frame):
    """Headless 환경에서도 안전하게 imshow 시도."""
    global HEADLESS, _window_disabled
    if HEADLESS or _window_disabled:
        return
    try:
        cv2.imshow(win, frame)
    except Exception:
        _window_disabled = True
        HEADLESS = True


# ══════════════════════════════════════════════
# 설정
# ══════════════════════════════════════════════
CAMERA_W, CAMERA_H, CAMERA_FPS = 640, 480, 30

USE_FINGERS = ["THUMB", "INDEX"]
VISIBLE_FINGERS = {"THUMB", "INDEX"}

# DClaw 조인트 매핑
# INDEX 각도 → 중지 하드웨어 조인트(MFJ20~22)로 투영
DCLAW_JOINTS = {
    "THUMB": ["THJ30", "THJ31", "THJ32"],
    "INDEX": ["MFJ20", "MFJ21", "MFJ22"],
}

JOINT_ORIENTATION = {
    "THUMB": [-1, -1, -1],
    "INDEX": [-1, -1, -1],
}

# qpos 제어 파라미터
GLOBAL_QPOS_SIGN = -1
QPOS_GAIN = 0.5
QPOS_SMOOTH_ALPHA = 0.5
QPOS_STEP_MAX = 0.05
CLAMP_MIN, CLAMP_MAX = -1.57, 1.57

# 보완각 시각화 (r 키 토글)
complement_visual_enabled = True

# 제로 정렬 오프셋 & 스무딩 상태
ZERO_QPOS_REF = {f: {} for f in USE_FINGERS}
_prev_qpos_cmd = {}

# 엄지 부호 패턴 (t 키 순환)
THUMB_SIGN_PATTERNS = [
    [1, 1, 1], [-1, -1, -1], [-1, 1, 1], [1, -1, 1],
    [1, 1, -1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1],
]
THUMB_PATTERN_IDX = 0

# ══════════════════════════════════════════════
# DClaw 제어
# ══════════════════════════════════════════════
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "universal_robots_ur5e_with_dclaw", "dclaw_two_finger", "dclaw3xh.xml"
)
model, data, viewer = init_mujoco(MODEL_PATH)


def set_zero_from_angles(angles_raw):
    """현재 손 각도를 기준으로 qpos=0 오프셋 저장."""
    for finger in USE_FINGERS:
        joints = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
        for j in joints:
            rawv = angles_raw.get(finger, {}).get(j)
            disp = apply_complement_transform(finger, rawv, complement_visual_enabled)
            q = map_angle_to_qpos(
                finger, j, disp,
                joint_orientation=JOINT_ORIENTATION,
                global_sign=GLOBAL_QPOS_SIGN,
                gain=QPOS_GAIN,
            )
            ZERO_QPOS_REF.setdefault(finger, {})[j] = q if q is not None else 0.0
    _prev_qpos_cmd.clear()


def control_dclaw(angles_raw):
    """손 각도 → DClaw qpos 매핑 & 적용."""
    if model is None or data is None:
        return
    for finger in USE_FINGERS:
        names = DCLAW_JOINTS.get(finger, [])
        joints = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
        for idx, j in enumerate(joints):
            if idx >= len(names):
                continue
            rawv = angles_raw.get(finger, {}).get(j)
            disp = apply_complement_transform(finger, rawv, complement_visual_enabled)
            qpos_t = map_angle_to_qpos(
                finger, j, disp,
                joint_orientation=JOINT_ORIENTATION,
                global_sign=GLOBAL_QPOS_SIGN,
                gain=QPOS_GAIN,
            )
            qpos_t -= ZERO_QPOS_REF.get(finger, {}).get(j, 0.0)
            jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, names[idx])
            if jid < 0:
                continue
            adr = model.jnt_qposadr[jid]
            prev = _prev_qpos_cmd.get(names[idx], float(data.qpos[adr]))
            smoothed = apply_smoothing(
                qpos_t, prev,
                alpha=QPOS_SMOOTH_ALPHA,
                step_max=QPOS_STEP_MAX,
                clamp_min=CLAMP_MIN, clamp_max=CLAMP_MAX,
            )
            data.qpos[adr] = smoothed
            _prev_qpos_cmd[names[idx]] = smoothed

    mj.mj_forward(model, data)
    if viewer and viewer.is_running():
        viewer.sync()


def print_selected_qpos():
    if model is None:
        return
    for finger in USE_FINGERS:
        names = DCLAW_JOINTS.get(finger, [])
        order = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
        parts = []
        for idx, jn in enumerate(order):
            if idx >= len(names):
                continue
            jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, names[idx])
            if jid < 0:
                continue
            parts.append(f"{jn}={data.qpos[model.jnt_qposadr[jid]]:.3f}")
        print(f"  {finger}: {', '.join(parts)}")


def print_all_qpos():
    if model is None:
        return
    items = []
    for j in range(model.njnt):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        items.append(f"{name}={data.qpos[model.jnt_qposadr[j]]:.3f}")
    for i in range(0, len(items), 6):
        print("  " + "  ".join(items[i:i + 6]))


# ══════════════════════════════════════════════
# 초기화
# ══════════════════════════════════════════════
pipe, serial, align, depth_scale, intr, profile = open_realsense(
    width=CAMERA_W, height=CAMERA_H, fps=CAMERA_FPS, want_depth=True,
)
print(f"[INFO] RealSense serial={serial}")
hands = init_mediapipe_hands()

log_enabled = False
log_f = None
log_writer = None
t0 = time.time()
angles_raw = {}

# ══════════════════════════════════════════════
# 메인 루프
# ══════════════════════════════════════════════
try:
    while True:
        frames = align.process(pipe.wait_for_frames())
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        depth_img = np.asanyarray(depth_frame.get_data())
        img = np.asanyarray(color_frame.get_data())
        h, w = img.shape[:2]

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            lms = res.multi_hand_landmarks[0]
            pix = [
                (int(min(max(lm.x, 0), 1) * w), int(min(max(lm.y, 0), 1) * h))
                for lm in lms.landmark
            ]
            draw_landmarks(img, pix, list(range(21)), HAND_CONNECTIONS)

            # 각도 계산
            angles_raw = {f: {} for f in USE_FINGERS}
            for finger in USE_FINGERS:
                for i, j, k, name in FINGER_JOINTS[finger]:
                    raw = compute_joint_angle(pix, i, j, k, depth_img, depth_scale, intr)
                    angles_raw[finger][name] = raw

            # 시각화
            y0 = 26
            draw_text(img, "Mode: THUMB + INDEX (2-finger)", 10, 16, (255, 255, 255))
            for finger in VISIBLE_FINGERS:
                parts = []
                for i, j, k, name in FINGER_JOINTS[finger]:
                    ang = angles_raw.get(finger, {}).get(name)
                    if ang is not None:
                        disp = apply_complement_transform(finger, ang, complement_visual_enabled)
                        parts.append(f"{name}:{disp:5.1f}°")
                        draw_label_near(img, pix, j, f"{name}:{disp:.0f}°")
                        draw_angle_arc(img, pix, i, j, k, disp)
                if parts:
                    draw_text(img, f"{finger}: {' '.join(parts)}", 10, y0 + 20)
                    y0 += 20

            control_dclaw(angles_raw)

            # CSV 로깅
            if log_enabled and log_writer is not None:
                row = {"t": round(time.time() - t0, 4)}
                for f in USE_FINGERS:
                    joints = ["CMC", "MCP", "IP"] if f == "THUMB" else ["MCP", "PIP", "DIP"]
                    for j in joints:
                        v = angles_raw.get(f, {}).get(j)
                        row[f"{f}_{j}_RAW"] = round(v, 2) if v is not None else float("nan")
                        row[f"{f}_{j}_FLEX"] = round(flex_from_raw(v), 2) if v is not None else float("nan")
                log_writer.writerow(row)

        # 키 처리
        safe_imshow("Hand Retargeting (2-finger)", img)
        if not HEADLESS:
            key = cv2.waitKey(1) & 0xFF
        else:
            time.sleep(0.001)
            key = 255

        if key == ord("q"):
            break
        elif key == ord("s"):
            log_enabled = not log_enabled
            if log_enabled:
                log_f = open("angles_log.csv", "w", newline="")
                fields = ["t"]
                for f in USE_FINGERS:
                    for j in (["CMC", "MCP", "IP"] if f == "THUMB" else ["MCP", "PIP", "DIP"]):
                        fields += [f"{f}_{j}_RAW", f"{f}_{j}_FLEX"]
                log_writer = csv.DictWriter(log_f, fieldnames=fields)
                log_writer.writeheader()
                print("[Log] 기록 시작 → angles_log.csv")
            else:
                if log_f:
                    log_f.close()
                    log_f = log_writer = None
                print("[Log] 기록 중지 & 저장 완료")
        elif key == ord("r"):
            complement_visual_enabled = not complement_visual_enabled
            print(f"[Vis] 보완각 표시 = {complement_visual_enabled}")
        elif key == ord("c"):
            set_zero_from_angles(angles_raw)
            print("[Zero] 현재 자세 → qpos=0 기준 설정")
        elif key == ord("j"):
            print("[QPOS] 선택 조인트:")
            print_selected_qpos()
        elif key == ord("k"):
            print("[QPOS] 전체 조인트:")
            print_all_qpos()
        elif key == ord("t"):
            THUMB_PATTERN_IDX = (THUMB_PATTERN_IDX + 1) % len(THUMB_SIGN_PATTERNS)
            JOINT_ORIENTATION["THUMB"] = THUMB_SIGN_PATTERNS[THUMB_PATTERN_IDX]
            print(f"[Thumb] 부호 패턴 → {JOINT_ORIENTATION['THUMB']}")
        elif key == ord("x"):
            GLOBAL_QPOS_SIGN = -GLOBAL_QPOS_SIGN
            print(f"[Ctrl] GLOBAL_QPOS_SIGN → {GLOBAL_QPOS_SIGN:+d}")
        elif key == ord("g"):
            choices = [0.25, 0.5, 0.75, 1.0]
            try:
                ci = choices.index(QPOS_GAIN)
            except ValueError:
                ci = 0
            QPOS_GAIN = choices[(ci + 1) % len(choices)]
            print(f"[Ctrl] QPOS_GAIN → {QPOS_GAIN:.2f}")

finally:
    pipe.stop()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass
