import cv2
import mediapipe as mp
import numpy as np
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -------- MODEL SETUP --------
model_path = "pose_landmarker_lite.task"

BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO
)

# -------- SETTINGS --------
HOLD_TIME = 0.5  # seconds
VISIBILITY_THRESHOLD = 0.7

flex_start_time = None
flex_triggered = False
prev_left_angle = None
prev_right_angle = None

# -------- ANGLE FUNCTION --------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle

# -------- LOAD OVERLAY IMAGES --------
overlays = {
    "double_biceps": cv2.imread("pictures/double_biceps.png", cv2.IMREAD_UNCHANGED),
    "arnold": cv2.imread("pictures/arnold.png", cv2.IMREAD_UNCHANGED),
    "tricep": cv2.imread("pictures/spongebob.png", cv2.IMREAD_UNCHANGED)
}

# -------- FULLSCREEN WINDOW --------
window_name = "Flex Detector 💪"
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

def detect_pose(landmarks, w, h, nose_y):
    # ---- LANDMARKS ----
    ls = [landmarks[11].x*w, landmarks[11].y*h]  # left shoulder
    le = [landmarks[13].x*w, landmarks[13].y*h]  # left elbow
    lw = [landmarks[15].x*w, landmarks[15].y*h]  # left wrist

    rs = [landmarks[12].x*w, landmarks[12].y*h]  # right shoulder
    re = [landmarks[14].x*w, landmarks[14].y*h]  # right elbow
    rw = [landmarks[16].x*w, landmarks[16].y*h]  # right wrist

    left_angle = calculate_angle(ls, le, lw)
    right_angle = calculate_angle(rs, re, rw)
    shoulder_dist = abs(ls[0]-rs[0])

     # ---- ARNOLD BOW POSE (SIMPLIFIED & STRONGER) ----

    def arnold_check(flex_left=True):
        if flex_left:
            flex_angle = left_angle
            straight_angle = right_angle
            s_s, w_s = rs, rw
            s_f, w_f = ls, lw
        else:
            flex_angle = right_angle
            straight_angle = left_angle
            s_s, w_s = ls, lw
            s_f, w_f = rs, rw

        # flex arm bent
        flex_ok = 50 < flex_angle < 130

        # wrist near head area
        wrist_near_head = abs(w_f[0] - s_f[0]) < 150 and w_f[1] < s_f[1] + 100

        # straight arm mostly straight
        straight_ok = straight_angle > 140

        # straight arm pointing upward diagonal
        vec = np.array([w_s[0] - s_s[0], w_s[1] - s_s[1]])
        vec = vec / (np.linalg.norm(vec) + 1e-6)

        diagonal_up = vec[1] < -0.2  # upward
        outward = abs(vec[0]) > 0.2  # not vertical

        return flex_ok and wrist_near_head and straight_ok and diagonal_up and outward


    if arnold_check(True) or arnold_check(False):
        return "arnold", left_angle, right_angle

    # ---- DOUBLE BICEPS ----
    elbows_bent = 50 < left_angle < 120 and 50 < right_angle < 120
    wrists_above_elbows = lw[1] < le[1]+50 and rw[1] < re[1]+50
    elbows_out = abs(le[0]-ls[0]) > shoulder_dist*0.3 and abs(re[0]-rs[0]) > shoulder_dist*0.3
    wrists_near_head = (nose_y-200) < lw[1] < (nose_y+100) and (nose_y-200) < rw[1] < (nose_y+100)
    if elbows_bent and wrists_above_elbows and elbows_out and wrists_near_head:
        return "double_biceps", left_angle, right_angle
    

    # ---- SINGLE TRICEP FLEX ----
    left_tricep = 120 < left_angle < 170 and le[0] < ls[0]
    right_tricep = 120 < right_angle < 170 and re[0] > rs[0]
    if left_tricep or right_tricep:
        return "tricep", left_angle, right_angle

    return None, left_angle, right_angle

# -------- START CAMERA --------
with PoseLandmarker.create_from_options(options) as landmarker:

    cap = cv2.VideoCapture(0)
    timestamp = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, timestamp)
        timestamp += 33

        pose_name = None

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            nose_y = landmarks[0].y * h
            pose_name, left_angle, right_angle = detect_pose(landmarks, w, h, nose_y)

            # ---- STABILITY CHECK ----
            stable = False
            if prev_left_angle is not None and prev_right_angle is not None:
                if abs(left_angle - prev_left_angle) < 30 and abs(right_angle - prev_right_angle) < 30:
                    stable = True
            prev_left_angle = left_angle
            prev_right_angle = right_angle

            if not stable:
                pose_name = None  # require stability

            # ---- DEBUG LANDMARKS (was using when making) ----
            # for lm in [[landmarks[11].x*w, landmarks[11].y*h],
            #            [landmarks[13].x*w, landmarks[13].y*h],
            #            [landmarks[15].x*w, landmarks[15].y*h],
            #            [landmarks[12].x*w, landmarks[12].y*h],
            #            [landmarks[14].x*w, landmarks[14].y*h],
            #            [landmarks[16].x*w, landmarks[16].y*h]]:
            #     cv2.circle(frame, (int(lm[0]), int(lm[1])), 5, (0,255,0), -1)

        # -------- HOLD TIMER --------
        current_time = time.time()
        if pose_name:
            if flex_start_time is None:
                flex_start_time = current_time
            elif current_time - flex_start_time >= HOLD_TIME:
                flex_triggered = True
        else:
            flex_start_time = None
            flex_triggered = False

        # -------- FULL SCREEN OVERLAY -------- (Finished Version)
        if flex_triggered and pose_name and overlays.get(pose_name) is not None:
            overlay_img = overlays[pose_name]
            overlay_resized = cv2.resize(overlay_img, (w, h))
            if overlay_resized.shape[2] == 4:
                alpha = overlay_resized[:, :, 3] / 255.0
                alpha = np.stack([alpha]*3, axis=-1)
                overlay_rgb = overlay_resized[:, :, :3]
                frame = (alpha * overlay_rgb + (1-alpha)*frame).astype(np.uint8)
            else:
                frame = overlay_resized

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()
