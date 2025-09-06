import cv2
import math
import numpy as np
from collections import deque, defaultdict
import time
import csv

def apply_display_transform(finger, angle):
    """화면 표시(보완각)과 동일한 변환을 제어에도 적용.
    - complement_visual_enabled: 엄지에만 360-angle 적용
    """
    if angle is None:
        return None
    if complement_visual_enabled and angle > 0 and finger == "THUMB":
        return 360.0 - angle
    return angle

# 선택적 라이브러리 임포트 (없어도 실행 가능)
try:
    import mediapipe as mp
    mediapipe_available = True
except ImportError:
    mp = None
    mediapipe_available = False
    print("Warning: mediapipe not available. Hand tracking disabled.")

try:
    import pyrealsense2 as rs
    realsense_available = True
except ImportError:
    rs = None
    realsense_available = False
    print("Warning: pyrealsense2 not available. RealSense functionality disabled.")

try:
    import mujoco as mj
    import mujoco.viewer
    mujoco_available = True
except ImportError:
    mj = None
    mujoco_available = False
    print("Warning: mujoco not available. Simulation disabled.")

# MediaPipe 손 연결 구조 정의
HAND_CONNECTIONS = [
    # 손목에서 손가락 시작점
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
    # 엄지
    (1, 2), (2, 3), (3, 4),
    # 검지
    (5, 6), (6, 7), (7, 8),
    # 중지
    (9, 10), (10, 11), (11, 12),
    # 약지
    (13, 14), (14, 15), (15, 16),
    # 소지
    (17, 18), (18, 19), (19, 20),
    # 손바닥 연결
    (5, 9), (9, 13), (13, 17)
]

# ==================== 설정 및 상수 ====================

# RealSense 카메라 설정
W, H, FPS = 640, 480, 30

# 사용할 손가락
USE_FINGERS = ["THUMB", "INDEX", "MIDDLE"]

# 표시할 손가락 (시각화용)
VISIBLE_FINGERS = {"THUMB", "INDEX", "MIDDLE"}

# 실시간 토글 가능한 보완각 시각화 옵션 (r 키로 전환)
complement_visual_enabled = True  # False=원각, True=보완각(360-angle)
debug_overlay_enabled = True  # 디버그 오버레이 표시 플래그(키 토글 없음)
AUTO_BASELINE_ENABLED = True   # 손가락 완전 펴짐(raw 증가) 감지 시 baseline 자동 상향 조정
BASE_DEADBAND_DEG = 2.0        # deadband (펴짐 판정) 각도 차이

# 관절 인덱스 정의 (MediaPipe: 0=wrist)
FINGERS = {
    "THUMB":  [(0, 1, 2, "CMC"), (1, 2, 3, "MCP"), (2, 3, 4, "IP")],
    "INDEX":  [(0, 5, 6, "MCP"), (5, 6, 7, "PIP"), (6, 7, 8, "DIP")],
    "MIDDLE": [(0, 9, 10, "MCP"), (9, 10, 11, "PIP"), (10, 11, 12, "DIP")],
    "RING":   [(0, 13, 14, "MCP"), (13, 14, 15, "PIP"), (14, 15, 16, "DIP")],
    "PINKY":  [(0, 17, 18, "MCP"), (17, 18, 19, "PIP"), (18, 19, 20, "DIP")],
}


# 원하는 MuJoCo 사용 범위 (라디안) - 기본 ±1.57 적용 여부
CLAMP_QPOS_SYMM = True
CLAMP_QPOS_MIN = -1.57
CLAMP_QPOS_MAX =  1.57
STANDARDIZE_JOINT_RANGE = True  # Option B: 모든 조인트를 동일한 대칭 범위로 매핑
# 엄지 리타게팅 qpos 방향 반전 (True면 굽힐 때 기존과 반대 부호)
REVERSE_THUMB_IN_MAPPING = True
# 전역 qpos 방향(필요 시 전체 반전용 토글, 'x' 키로 전환)
GLOBAL_QPOS_SIGN = -1  # +1 기본, -1로 두면 전체 반대 방향
# 매핑 모드: 'signed_angle' (0~360 → -180~180 직접 매핑), 'bend' (기존 굴곡 기반)
MAP_MODE = 'signed_angle'
# qpos 명령 크기 스케일 및 필터링
QPOS_GAIN = 0.5            # 전체 스케일 (0.1~1.0 권장)
QPOS_SMOOTH_ALPHA = 0.5    # 지수평활 알파 (0=무, 1=즉시)
QPOS_STEP_MAX = 0.05       # 프레임당 최대 변화량(rad)

# (리셋 기능 제거됨)

# 'c' 제로 정렬용: 현재 손 각도를 기준으로 로봇 qpos=0이 되도록 하는 오프셋 저장소
ZERO_QPOS_REF = {f: {} for f in FINGERS}

def set_zero_from_angles(angles_raw):
    """현재 각도를 기준으로 각 조인트의 qpos=0이 되도록 오프셋을 저장."""
    for finger in USE_FINGERS:
        joints = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
        for j in joints:
            rawv = angles_raw.get(finger, {}).get(j) if finger in angles_raw else None
            raw_disp = apply_display_transform(finger, rawv)
            q = map_angle_to_dclaw(finger, j, raw_disp)
            ZERO_QPOS_REF.setdefault(finger, {})[j] = q if q is not None else 0.0
    # 스무딩 상태 초기화 (현재 기준으로 0에 수렴하도록)
    _prev_qpos_cmd.clear()

# 이전 프레임 명령 저장 (스무딩/속도 제한용)
_prev_qpos_cmd = {}
# 캘리브레이션 baseline raw angles 저장
calib_raw = {f: {} for f in FINGERS}

# 각 조인트의 굴곡 범위 (도)
RANGE_DEG = {
    "THUMB":  {"CMC": (0, 180), "MCP": (0, 180), "IP": (0, 180)},
    "INDEX":  {"MCP": (0, 180), "PIP": (0, 180), "DIP": (0, 180)},
    "MIDDLE": {"MCP": (0, 180), "PIP": (0, 180), "DIP": (0, 180)},
}

# 버퍼 설정
BUF_SEC = 1.0
DERIV_THR = 1.5  # deg/s
STD_THR = 3.0    # 정지 시 표준편차 허용치 (도)
FPS_EST = 30.0
N_BUF = int(BUF_SEC * FPS_EST)

# DClaw 조인트 이름 (실제 모델에 맞게)
DCLAW_JOINTS = {
    "THUMB":  ["THJ30", "THJ31", "THJ32"],  # 엄지
    "INDEX":  ["FFJ10", "FFJ11", "FFJ12"],  # 검지
    "MIDDLE": ["MFJ20", "MFJ21", "MFJ22"]   # 중지
}

# ==================== DClaw 제어 ====================

# DClaw 모델 로드 (참고 코드 방식)
model_path = "/home/songwoo/Desktop/work_dir/realsense_hand_retargetting/universal_robots_ur5e_with_dclaw/dclaw/dclaw3xh.xml"

try:
    model = mj.MjModel.from_xml_path(model_path)
    data = mj.MjData(model)
    
    # 카메라 설정
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    cam.distance = 1.0
    
    # 시각화 옵션
    opt = mj.MjvOption()
    
    # 뷰어 시작
    viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    mujoco_available = True
    print("[MuJoCo] DClaw 시뮬레이션 초기화 완료")
    
except Exception as e:
    print(f"[MuJoCo] 초기화 실패: {e}")
    print("[MuJoCo] 콘솔 출력 모드로 실행합니다")
    mujoco_available = False
    model = None
    data = None
    viewer = None

def map_angle_to_dclaw(finger, joint, raw_angle):
    """raw 인간 관절 각(펴짐≈baseline)을 DClaw qpos로 매핑.
    - 서명값 사용: delta = baseline - raw
      * 굴곡(raw < baseline)   → delta > 0  → qpos 양수
      * 과신전(raw > baseline) → delta < 0  → qpos 음수
    - 캘리브레이션 전(미설정): baseline=180 가정.
    - 정규화: norm_signed = clamp(delta / min(baseline, 180), -1, 1)
    - 데드밴드: |delta| < BASE_DEADBAND_DEG → norm_signed = 0
    """
    if raw_angle is None:
        return 0.0
    raw_c = min(max(raw_angle, 0.0), 360.0)

    # 조인트 인덱스/방향 (MuJoCo 유무와 무관하게 계산)
    order = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
    try:
        jidx = order.index(joint)
    except ValueError:
        jidx = 0
    sdir = JOINT_ORIENTATION.get(finger, [1, 1, 1])
    sdir = sdir[jidx] if jidx < len(sdir) else 1

    if MAP_MODE == 'signed_angle':
        # 0~360 → -180~180 직접 매핑 후, 요청대로 (signed_deg - 360) 사용
        # signed_deg = raw_c if raw_c <= 180.0 else raw_c - 360.0
        deg = raw_c - 180.0
        qpos_target = math.radians(deg) * sdir * GLOBAL_QPOS_SIGN
        # 스케일 적용
        qpos_target *= QPOS_GAIN
        if CLAMP_QPOS_SYMM:
            if qpos_target < CLAMP_QPOS_MIN:
                qpos_target = CLAMP_QPOS_MIN
            elif qpos_target > CLAMP_QPOS_MAX:
                qpos_target = CLAMP_QPOS_MAX
        return qpos_target



def control_dclaw(angles_raw):
    """raw(사람 관절 각, 펴짐≈180) -> bend -> qpos 매핑 후 적용"""
    joints_by_finger = {f: (["CMC", "MCP", "IP"] if f == "THUMB" else ["MCP", "PIP", "DIP"]) for f in USE_FINGERS}
    for finger, joints in joints_by_finger.items():
        names = DCLAW_JOINTS.get(finger, [])
        for idx, j in enumerate(joints):
            if idx >= len(names):
                continue
            rawv = angles_raw.get(finger, {}).get(j)
            raw_disp = apply_display_transform(finger, rawv)
            qpos_t = map_angle_to_dclaw(finger, j, raw_disp)
            # 제로 오프셋 적용
            qpos_t -= ZERO_QPOS_REF.get(finger, {}).get(j, 0.0)
            jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, names[idx])
            if jid < 0:
                continue
            adr = model.jnt_qposadr[jid]
            # 스무딩 및 속도 제한 적용
            name_key = names[idx]
            prev_cmd = _prev_qpos_cmd.get(name_key, float(data.qpos[adr]))
            # 지수평활
            smoothed = (1.0 - QPOS_SMOOTH_ALPHA) * prev_cmd + QPOS_SMOOTH_ALPHA * qpos_t
            # 프레임당 변화량 제한
            step = smoothed - prev_cmd
            if step > QPOS_STEP_MAX:
                smoothed = prev_cmd + QPOS_STEP_MAX
            elif step < -QPOS_STEP_MAX:
                smoothed = prev_cmd - QPOS_STEP_MAX
            # 범위 클램프
            if CLAMP_QPOS_SYMM:
                if smoothed < CLAMP_QPOS_MIN:
                    smoothed = CLAMP_QPOS_MIN
                elif smoothed > CLAMP_QPOS_MAX:
                    smoothed = CLAMP_QPOS_MAX
            data.qpos[adr] = smoothed
            _prev_qpos_cmd[name_key] = smoothed
    mj.mj_forward(model, data)
    if viewer and viewer.is_running():
        viewer.sync()

def compute_qpos_targets(angles_raw):
    """현재 raw 각도로부터 각 DClaw 조인트 타겟 qpos 계산 (viewer 적용 전 디버그용)."""
    results = {f: {} for f in USE_FINGERS}
    for finger in USE_FINGERS:
        joints = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
        for j in joints:
            rawv = angles_raw.get(finger, {}).get(j) if finger in angles_raw else None
            raw_disp = apply_display_transform(finger, rawv)
            q = map_angle_to_dclaw(finger, j, raw_disp)
            # 제로 오프셋 적용
            q -= ZERO_QPOS_REF.get(finger, {}).get(j, 0.0)
            results[finger][j] = q
    return results

def get_current_qpos():
    """MuJoCo 실제 현재 qpos (선택된 DClaw 조인트) 조회"""
    if not mujoco_available or model is None:
        return None
    cur = {f: {} for f in USE_FINGERS}
    for finger in USE_FINGERS:
        joint_names = DCLAW_JOINTS.get(finger, [])
        order = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
        for idx, jn in enumerate(order):
            if idx >= len(joint_names):
                continue
            mj_name = joint_names[idx]
            try:
                jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, mj_name)
                if jid < 0:
                    continue
                adr = model.jnt_qposadr[jid]
                cur[finger][jn] = float(data.qpos[adr])
            except Exception:
                continue
    return cur

# ==================== RealSense 및 MediaPipe 설정 ====================
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
profile = pipe.start(cfg)
align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

color_prof = profile.get_stream(rs.stream.color).as_video_stream_profile()
intr = color_prof.get_intrinsics()

# MediaPipe Hands 설정
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# 버퍼 초기화
angle_buf = {f: {j: deque(maxlen=N_BUF) for (_, _, _, j) in FINGERS[f] if f in USE_FINGERS} for f in FINGERS}
tipdist_buf = {f: deque(maxlen=N_BUF) for f in USE_FINGERS}

# 캘리브레이션 데이터
calib = defaultdict(dict)

# 로깅 변수
log_enabled = True
log_f = None
log_writer = None
t0 = time.time()

# ==================== 헬퍼 함수 ====================

def flex_from_raw(raw_angle):
    """관절 원각(raw_angle: 0~360) -> 굴곡(flex) 도수.
    정의:
      - 0~180° 구간: 펴짐=180°, 굴곡 시 각도 감소 → flex = 180 - raw
      - 180° 초과(과신전): flex = 0 (굴곡 없음)
      - 결과: 0(펴짐 또는 과신전) ~ 180(이론적 최대 굴곡). 실제 사람 손은 120~150 근처.
    """
    if raw_angle is None:
        return None
    if raw_angle >= 180:
        return 0.0
    return 180.0 - raw_angle

# 조인트 방향(필요시 -1로 반전). 길이=3 (THUMB=CMC,MCP,IP / 다른 손가락=MCP,PIP,DIP)
JOINT_ORIENTATION = {
    # INDEX는 현재 동작이 올바르므로 기준 유지
    # THUMB는 반대로 움직인다고 하여 INDEX와 같은 방향으로 맞춤
    # MIDDLE은 MuJoCo 축이 INDEX와 반대여서 보정이 필요 → 부호 반전
    "THUMB": [1, 1, 1],
    "INDEX": [1, 1, 1],
    "MIDDLE": [-1, -1, -1],
}

# 엄지 부호 패턴 순환 (t 키)
THUMB_SIGN_PATTERNS = [
    [1, 1, 1],
    [-1, -1, -1],
    [-1, 1, 1],
    [1, -1, 1],
    [1, 1, -1],
    [-1, -1, 1],
    [-1, 1, -1],
    [1, -1, -1],
]
THUMB_PATTERN_IDX = 0  # 초기값을 [1,1,1]과 일치시킴

# 자동 방향 보정 플래그 (첫 충분한 굴곡 관측 시 qpos를 양수 방향으로 강제)
from collections import defaultdict as _dd
_auto_sign_fixed = _dd(dict)  # _auto_sign_fixed[finger][joint] = True after set


def draw_text(img, text, x, y, color=(0, 255, 0)):
    """이미지에 텍스트 그리기"""
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

def angle_2d(a, b, c):
    """2D 관절 내측/외측 포함 전체 0~360° 각도 계산
    ∠ABC (B가 꼭짓점). 기존 구현은 0~180°로 접혔기 때문에 180° 초과(과신전) 정보가 사라졌음.
    교차곱의 부호로 방향성을 보존해 atan2(cross, dot) 사용 → 0~360° 반환.
    """
    if a is None or b is None or c is None:
        return None
    a = a.astype(float)
    b = b.astype(float)
    c = c.astype(float)
    ba = a - b
    bc = c - b
    nba = np.linalg.norm(ba)
    nbc = np.linalg.norm(bc)
    if nba == 0 or nbc == 0:
        return None
    # 정규화 후 내적/외적(z성분) 계산
    ba_n = ba / nba
    bc_n = bc / nbc
    dot = float(np.clip(np.dot(ba_n, bc_n), -1.0, 1.0))
    # 2D cross z성분: x1*y2 - y1*x2
    cross_z = float(ba_n[0] * bc_n[1] - ba_n[1] * bc_n[0])
    angle_rad = math.atan2(cross_z, dot)   # -pi ~ pi
    angle_deg = math.degrees(angle_rad)
    if angle_deg < 0:
        angle_deg += 360.0  # 0 ~ 360
    return angle_deg

def angle_3d_with_depth(pix_a, pix_b, pix_c, depth_img, depth_scale, intr):
    """깊이 정보를 활용한 향상된 각도 계산"""
    if pix_a is None or pix_b is None or pix_c is None:
        return None
    
    try:
        def get_depth_at_pixel(pixel_coords, depth_img, depth_scale):
            x, y = pixel_coords
            if 0 <= x < depth_img.shape[1] and 0 <= y < depth_img.shape[0]:
                depth_value = depth_img[y, x] * depth_scale * 1000  # mm
                return depth_value if depth_value > 0 else None
            return None

        depth_a = get_depth_at_pixel(pix_a, depth_img, depth_scale)
        depth_b = get_depth_at_pixel(pix_b, depth_img, depth_scale)
        depth_c = get_depth_at_pixel(pix_c, depth_img, depth_scale)
        if depth_a is None or depth_b is None or depth_c is None:
            return None

        angle_2d_result = angle_2d(np.array(pix_a), np.array(pix_b), np.array(pix_c))
        if angle_2d_result is None:
            return None

        depth_diff_ab = abs(depth_a - depth_b)
        depth_diff_bc = abs(depth_c - depth_b)
        avg_depth_diff = (depth_diff_ab + depth_diff_bc) / 2.0
        correction_factor = 1.0 + (avg_depth_diff / 500.0)
        corrected_angle = angle_2d_result * correction_factor
        return min(corrected_angle, 240.0)
    except Exception as e:
        # 디버그용 출력 (과도한 로그 방지 위해 희박한 오류 상황에서만)
        # print(f"깊이 기반 각도 계산 오류: {e}")
        return None

def draw_label_near(img, pix, idx, text, dy=-8, dx=6, color=(255, 255, 255)):
    """랜드마크 근처에 라벨 표시"""
    u, v = pix[idx]
    cv2.putText(img, text, (u + dx, v + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, (u + dx, v + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

def draw_angle_arc(img, pix, i, j, k, measured_angle, radius=30, color=(0, 255, 255), thickness=2, fill_alpha=0.25):
    """측정된 관절 각도(0~360)를 반영하여 부채꼴(호) 시각화
    - measured_angle: angle_2d(or 3d)에서 나온 0~360 실각도
    - 기존 구현은 항상 더 작은(<=180) 호만 그림 → 210° 등 과신전 표현 안 맞음
    - 여기서는 실제 측정각이 작은 호보다 크면 큰 호(360-small)를 그린다
    """
    if measured_angle is None:
        return
    center = pix[j]
    p_i = np.array(pix[i], dtype=float)
    p_j = np.array(pix[j], dtype=float)
    p_k = np.array(pix[k], dtype=float)
    v1 = p_i - p_j
    v2 = p_k - p_j
    if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
        return
    v1n = v1 / np.linalg.norm(v1)
    v2n = v2 / np.linalg.norm(v2)
    a1 = math.degrees(math.atan2(v1n[1], v1n[0])) % 360
    a2 = math.degrees(math.atan2(v2n[1], v2n[0])) % 360
    # 작은 호(<=180) 크기 계산
    raw_diff = (a2 - a1) % 360
    if raw_diff <= 0:
        raw_diff += 360
    if raw_diff > 180:
        small_arc = 360 - raw_diff
        small_from = a2
        small_to = a1  # a2 -> a1 경로가 작은 호
    else:
        small_arc = raw_diff
        small_from = a1
        small_to = a2  # a1 -> a2 경로가 작은 호
    # 실제 표시할 호 길이 결정
    use_large = measured_angle > small_arc + 1.0 and measured_angle > 180
    if use_large:
        arc_len = 360 - small_arc
        # 큰 호는 작은 호의 반대 방향: small_to -> small_from
        start_angle = small_to % 360
        end_angle = (start_angle + arc_len) % 360
    else:
        arc_len = small_arc
        start_angle = small_from % 360
        end_angle = (start_angle + arc_len) % 360
    # OpenCV ellipse는 start<end에서만 직관적으로 동작, 큰 호(>180)도 가능
    # 하지만 end<start가 되면 wrap 처리 → 이를 위해 포인트 샘플링 직접 구현
    def sample_arc(cx, cy, r, start_deg, length_deg, steps):
        angs = np.linspace(start_deg, start_deg + length_deg, steps)
        pts = []
        for a in angs:
            rad = math.radians(a % 360)
            x = int(cx + r * math.cos(rad))
            y = int(cy + r * math.sin(rad))
            pts.append([x, y])
        return np.array(pts, dtype=np.int32)
    # 샘플 해상도: 길이에 비례 (최소 8)
    steps = max(8, int(arc_len / 6))  # 약 6° 간격
    arc_pts = sample_arc(center[0], center[1], radius, start_angle, arc_len, steps)
    # 호 그리기
    for idx in range(1, len(arc_pts)):
        cv2.line(img, tuple(arc_pts[idx-1]), tuple(arc_pts[idx]), color, thickness)
    # 채우기 (옵션)
    if arc_len > 5 and fill_alpha > 0:
        poly_pts = np.vstack([center, arc_pts])
        overlay = img.copy()
        cv2.fillPoly(overlay, [poly_pts], color)
        cv2.addWeighted(overlay, fill_alpha, img, 1 - fill_alpha, 0, img)

def draw_landmarks(img, pix, visible_idx, visible_conns):
    """랜드마크와 연결선 그리기"""
    for i in visible_idx:
        u, v = pix[i]
        cv2.circle(img, (u, v), 3, (0, 255, 0), -1)
    for a, b in visible_conns:
        ua, va = pix[a]
        ub, vb = pix[b]
        cv2.line(img, (ua, va), (ub, vb), (0, 255, 0), 1)

# ==================== 메인 루프 ====================

# 라이브러리 사용 가능성 확인
if not realsense_available:
    print("Error: RealSense library not available. Cannot run hand tracking.")
    exit(1)

if not mediapipe_available:
    print("Error: MediaPipe library not available. Cannot run hand detection.")
    exit(1)

try:
    while True:
        # 프레임 획득
        frames = pipe.wait_for_frames()
        frames = align.process(frames)
        depth = frames.get_depth_frame()
        color = frames.get_color_frame()
        if not depth or not color:
            continue

        depth_img = np.asanyarray(depth.get_data())
        img = np.asanyarray(color.get_data())
        h, w = img.shape[:2]

        # MediaPipe 처리
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        if res.multi_hand_landmarks:
            lms = res.multi_hand_landmarks[0]

            # 2D 좌표 계산
            pix = [(int(min(max(lm.x, 0), 1) * w), int(min(max(lm.y, 0), 1) * h)) for lm in lms.landmark]

            # 손의 kinematic 구조 시각화
            draw_landmarks(img, pix, list(range(21)), HAND_CONNECTIONS)

            # 각도 계산 (깊이 정보 활용)
            angles_raw = {f: {} for f in USE_FINGERS}
            angles_bend = {f: {} for f in USE_FINGERS}
            for finger in USE_FINGERS:
                for i, j, k, name in FINGERS[finger]:
                    angle_3d = angle_3d_with_depth(pix[i], pix[j], pix[k], depth_img, depth_scale, intr)
                    if angle_3d is None:
                        angle_3d = angle_2d(np.array(pix[i]), np.array(pix[j]), np.array(pix[k]))
                    raw_angle = angle_3d
                    bend = flex_from_raw(raw_angle)
                    angles_raw[finger][name] = raw_angle
                    angles_bend[finger][name] = bend

            # 시각화할 손가락 필터링
            fingers_show = {k: v for k, v in FINGERS.items() if k in VISIBLE_FINGERS}

            # 텍스트로 각도 요약 표시
            y0 = 26
            for finger, triples in fingers_show.items():
                parts = []
                for i, j, k, name in triples:
                    ang = angle_3d_with_depth(pix[i], pix[j], pix[k], depth_img, depth_scale, intr)
                    if ang is None:
                        ang = angle_2d(np.array(pix[i]), np.array(pix[j]), np.array(pix[k]))
                    if ang is not None:
                        parts.append(f"{name}:{ang:5.1f}°")
                if parts:
                    draw_text(img, f"{finger}: {' '.join(parts)}", 10, y0)
                    y0 += 20

            # 각 조인트에 각도 라벨 표시 및 부채꼴 시각화
            for finger, triples in fingers_show.items():
                for i, j, k, name in triples:
                    ang = angle_3d_with_depth(pix[i], pix[j], pix[k], depth_img, depth_scale, intr)
                    if ang is None:
                        ang = angle_2d(np.array(pix[i]), np.array(pix[j]), np.array(pix[k]))
                    if ang is not None:
                        # 표시용 각도 (호 뒤집기 옵션 적용) - 엄지에만 적용
                        disp_ang = 360.0 - ang if (complement_visual_enabled and ang > 0 and finger == "THUMB") else ang
                        draw_label_near(img, pix, j, f"{name}:{disp_ang:.0f}°")
                        draw_angle_arc(img, pix, i, j, k, disp_ang)

            # 디버그 오버레이
            if debug_overlay_enabled:
                qpos_targets = compute_qpos_targets(angles_raw)
                qpos_actual = get_current_qpos()
                dbg_lines = [
                    "[DEBUG] raw/base/bend(n)/qpos (mode=%s, gain=%.2f, alpha=%.2f, step=%.2f, autoBase=%s, sign=%s)" % (
                        MAP_MODE, QPOS_GAIN, QPOS_SMOOTH_ALPHA, QPOS_STEP_MAX,
                        "ON" if AUTO_BASELINE_ENABLED else "OFF",
                        "+1" if GLOBAL_QPOS_SIGN >= 0 else "-1"
                    )
                ] 
                for finger in USE_FINGERS:
                    joints = ["CMC", "MCP", "IP"] if finger == "THUMB" else ["MCP", "PIP", "DIP"]
                    parts = []
                    for jn in joints:
                        r = angles_raw.get(finger, {}).get(jn)
                        b = calib_raw.get(finger, {}).get(jn)
                        bd = angles_bend.get(finger, {}).get(jn)
                        qp = qpos_targets.get(finger, {}).get(jn)
                        if r is None:
                            continue
                        # qpos 실제 값 vs 타겟 (실제는 아직 이전 frame일 수 있음)
                        if mujoco_available and model is not None:
                            # 실제 현재 qpos (모델 기준) 가져오기
                            joint_names = DCLAW_JOINTS.get(finger, [])
                            if finger == "THUMB":
                                order = ["CMC", "MCP", "IP"]
                            else:
                                order = ["MCP", "PIP", "DIP"]
                            try:
                                idx = order.index(jn)
                                mj_name = joint_names[idx]
                                jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, mj_name)
                                if jid >= 0:
                                    adr = model.jnt_qposadr[jid]
                                    q_actual = data.qpos[adr]
                                else:
                                    q_actual = None
                            except Exception:
                                q_actual = None
                        else:
                            q_actual = None
                        # baseline 기반 bend/norm 재계산 (서명값 delta; 과신전은 음수)
                        base_ref = b if (b is not None and b > 0) else 180.0
                        base_eff2 = min(base_ref, 180.0)
                        r_clip = None
                        norm2 = None
                        if r is not None:
                            r_clip = min(max(r, 0.0), 360.0)
                            bend2 = max(0.0, base_eff2 - min(r_clip, base_eff2))
                            delta2 = base_ref - r_clip
                            if abs(delta2) < BASE_DEADBAND_DEG:
                                norm2 = 0.0
                            else:
                                norm2 = delta2 / base_eff2 if base_eff2 > 0 else 0.0
                        if q_actual is not None:
                            parts.append(f"{jn}:{r:5.1f}/{base_ref:5.1f}/{bd if bd is not None else '-':>5}({norm2 if norm2 is not None else 0:.2f})/{qp:5.3f}|{q_actual:5.3f}")
                        else:
                            parts.append(f"{jn}:{r:5.1f}/{base_ref:5.1f}/{bd if bd is not None else '-':>5}({norm2 if norm2 is not None else 0:.2f})/{qp:5.3f}")
                    if parts:
                        dbg_lines.append(f"{finger}: " + ' '.join(parts))
                # QPOS 요약 한 줄
                if qpos_actual:
                    flat = []
                    for f in USE_FINGERS:
                        for jn, val in qpos_actual.get(f, {}).items():
                            flat.append(f"{f[0]}-{jn}:{val:.2f}")
                    if flat:
                        dbg_lines.append("QPOS:" + ' '.join(flat))
                # 배경 박스
                box_w = 560
                box_h = 16 * (len(dbg_lines) + 1)
                overlay = img.copy()
                cv2.rectangle(overlay, (w - box_w - 10, 10), (w - 10, 10 + box_h), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
                y_off = 28
                for ln in dbg_lines:
                    draw_text(img, ln, w - box_w, y_off, (255, 255, 0))
                    y_off += 16

            # DClaw 제어
            control_dclaw(angles_raw)

            # CSV 로깅
            now = time.time() - t0
            if log_enabled and log_writer is not None:
                row = {"t": now}
                for f in USE_FINGERS:
                    joints = ["CMC", "MCP", "IP"] if f == "THUMB" else ["MCP", "PIP", "DIP"]
                    for j in joints:
                        rawv = angles_raw.get(f, {}).get(j)
                        bendv = angles_bend.get(f, {}).get(j)
                        row[f"{f}_{j}_RAW"] = round(rawv, 2) if rawv is not None else None
                        row[f"{f}_{j}_BEND"] = round(bendv, 2) if bendv is not None else None
                    row[f"{f}_tipm"] = tipdist_buf[f][-1] if tipdist_buf[f] else None  # type: ignore
                log_writer.writerow(row)

    # 키 입력 처리
    # - q: 프로그램 종료
    # - s: CSV 로깅 토글 (시작/중지 및 파일 생성)
    # - r: 보완각(360-angle) 시각화 토글(엄지에만 적용)
    # - c: 현재 손 각도를 기준으로 제로 정렬(qpos=0 기준 설정)
    # - j: 현재 MuJoCo qpos 값 출력(시뮬레이터 활성화 시)
    # - t: 엄지 조인트 부호 패턴 순환(방향 교정)
    # - x: 전체 qpos 부호(방향) 반전 토글
    # - a: 매핑 모드 전환 (signed_angle ↔ bend)
    # - g: qpos 게인 값 순환 (0.25 → 0.5 → 0.75 → 1.0 → ...)
        cv2.imshow("RealSense + MediaPipe (angles)", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            log_enabled = not log_enabled
            if log_enabled:
                log_f = open("angles_log.csv", "w", newline="")
                fieldnames = ["t"]
                for f in USE_FINGERS:
                    joints = ["CMC", "MCP", "IP"] if f == "THUMB" else ["MCP", "PIP", "DIP"]
                    for j in joints:
                        fieldnames.append(f"{f}_{j}_RAW")
                        fieldnames.append(f"{f}_{j}_BEND")
                    fieldnames.append(f"{f}_tipm")
                log_writer = csv.DictWriter(log_f, fieldnames=fieldnames)
                log_writer.writeheader()
                print("[Log] angles_log.csv START")
            else:
                if log_f:
                    log_f.close()
                    log_f = None
                    log_writer = None
                print("[Log] STOP & saved.")
        if key == ord('r'):
            complement_visual_enabled = not complement_visual_enabled
            print(f"[Vis] complement_visual_enabled = {complement_visual_enabled}")
        if key == ord('c'):
            # 현재 각도를 기준으로 로봇 제로 정렬 설정
            if 'angles_raw' in locals():
                set_zero_from_angles(angles_raw)
                print("[Zero] ZERO_QPOS_REF updated. Current hand pose -> qpos 0")
        if key == ord('j') and mujoco_available:
            cur = get_current_qpos()
            if cur:
                lines = []
                for f, m in cur.items():
                    seg = ', '.join(f"{jn}={v:.3f}" for jn, v in m.items())
                    lines.append(f"{f}: {seg}")
                print("[QPOS]\n" + "\n".join(lines))
        if key == ord('t'):
            THUMB_PATTERN_IDX = (THUMB_PATTERN_IDX + 1) % len(THUMB_SIGN_PATTERNS)
            JOINT_ORIENTATION["THUMB"] = THUMB_SIGN_PATTERNS[THUMB_PATTERN_IDX]
            print(f"[Thumb] sign pattern -> {JOINT_ORIENTATION['THUMB']}")
        if key == ord('x'):
            GLOBAL_QPOS_SIGN = -GLOBAL_QPOS_SIGN
            print(f"[Ctrl] GLOBAL_QPOS_SIGN -> {GLOBAL_QPOS_SIGN:+d}")
        if key == ord('a'):
            MAP_MODE = 'signed_angle'
            print("[Map] signed_angle only (bend disabled)")
        if key == ord('g'):
            # 간단 사이클 0.25 -> 0.5 -> 0.75 -> 1.0 -> 0.25
            choices = [0.25, 0.5, 0.75, 1.0]
            try:
                i = choices.index(QPOS_GAIN)
            except ValueError:
                i = 0
            QPOS_GAIN = choices[(i + 1) % len(choices)]
            print(f"[Ctrl] QPOS_GAIN -> {QPOS_GAIN:.2f}")

finally:
    if realsense_available:
        pipe.stop()
    cv2.destroyAllWindows()
    if mujoco_available and 'viewer' in globals():
        viewer.close()  # MuJoCo viewer
