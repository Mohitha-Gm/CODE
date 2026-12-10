import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import torch

# ================================
# BACS SETUP (NO MODEL LOADING)
# Replace with your true training stats if available
# ================================
FRAME_WINDOW = 24
ideal_pose = torch.tensor([160.0, 90.0, 100.0])  # [SHA, SEW, EW] means
std_pose   = torch.tensor([15.0, 20.0, 25.0])    # std deviations

def compute_bacs(rep_np):
    rep = torch.tensor(rep_np, dtype=torch.float32)
    std = torch.maximum(std_pose, torch.tensor(1e-6))
    dev = torch.abs(rep - ideal_pose) / (2 * std)
    w = torch.tensor([0.4, 0.4, 0.2])
    return float(1.0 - torch.clamp(torch.mean(torch.sum(w * dev, dim=1)), 0, 1))

def resample_rep(rep, target_len=24):
    idx = np.linspace(0, len(rep) - 1, target_len)
    idx = np.round(idx).astype(int)
    return rep[idx]

# ================================
# Helpers
# ================================
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
        return 0
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))

def angle_from_horizontal(p1, p2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    return abs(np.degrees(np.arctan2(dy, dx)))

# ================================
# Pose setup
# ================================
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

# ================================
# Video IO
# ================================
cap = cv2.VideoCapture(
    r"C:\Users\Amma\Desktop\CODE\Inference_Videos\vd_2.mp4"
)

w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter(
    "pushup_output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

# ================================
# Parameters
# ================================
EW_REF = 100
EW_THRESH = 20
ANGLE_VAR_THRESH = 5

C1_MIN = 140
C1_MAX = 200

sew_hist = deque(maxlen=FRAME_WINDOW)
ew_hist = deque(maxlen=FRAME_WINDOW)

# ================================
# COUNTING LOGIC
# ================================
UP_THRESHOLD = 155
DOWN_THRESHOLD = 138

state = "UP"
pushup_count = 0
rep_form_ok = True

rep_results = []
rep_bacs_scores = []
rep_buffer = []

frame_idx = 0

# ================================
# Main Loop
# ================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    form = "GOOD"
    warnings = []

    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark

        def avg(a, b):
            return ((a.x + b.x) / 2,
                    (a.y + b.y) / 2,
                    (a.z + b.z) / 2)

        shoulder = avg(lm[11], lm[12])
        elbow    = avg(lm[13], lm[14])
        wrist    = avg(lm[15], lm[16])
        hip      = avg(lm[23], lm[24])
        ankle    = avg(lm[27], lm[28])

        SHA = calculate_angle(shoulder, hip, ankle)
        SEW = calculate_angle(shoulder, elbow, wrist)
        EW  = angle_from_horizontal(elbow, wrist)

        sew_hist.append(SEW)
        ew_hist.append(EW)

        # Store features for BACS
        if state == "DOWN":
            rep_buffer.append([SHA, SEW, EW])

        # ================================
        # C1 Rule
        # ================================
        if not (C1_MIN <= SHA <= C1_MAX):
            form = "BAD"
            warnings.append("C1 FAIL")

        # ================================
        # Temporal Rules
        # ================================
        if len(sew_hist) == FRAME_WINDOW:
            mean_EW = np.mean(ew_hist)
            diff = (
                abs(sew_hist[0]  - sew_hist[11]) +
                abs(sew_hist[11] - sew_hist[23])
            ) / 2

            if abs(mean_EW - EW_REF) < EW_THRESH:
                warnings.append("C4 FAIL")

            if diff <= ANGLE_VAR_THRESH:
                warnings.append("C6 FAIL")

        # ================================
        # REP INVALIDATION
        # ================================
        if form == "BAD" and frame_idx > 0:
            rep_form_ok = False

        # ================================
        # STATE MACHINE
        # ================================
        if state == "UP" and SEW <= DOWN_THRESHOLD:
            state = "DOWN"
            rep_form_ok = True
            rep_buffer = []

        elif state == "DOWN" and SEW >= UP_THRESHOLD:
            state = "UP"

            # ---------- BACS COMPUTE ----------
            if len(rep_buffer) >= 5:
                rep_arr = np.array(rep_buffer)
                rep_arr = resample_rep(rep_arr, FRAME_WINDOW)
                bacs = compute_bacs(rep_arr)
            else:
                bacs = 0.0

            rep_bacs_scores.append(bacs)

            # ---------- COUNT ----------
            if rep_form_ok:
                pushup_count += 1

            rep_results.append("GOOD" if rep_form_ok else "BAD")

        mp_draw.draw_landmarks(
            frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )

    # ================================
    # DISPLAY
    # ================================
    cv2.putText(frame, f"Pushups: {pushup_count}",
                (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

    cv2.putText(frame, f"State: {state}",
                (350, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 3)

    cv2.putText(frame, f"Form: {form}",
                (550, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0) if form=="GOOD" else (0,0,255), 3)

    frame_idx += 1
    out.write(frame)

    cv2.imshow("Pushup Validator", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================================
# Cleanup
# ================================
cap.release()
out.release()
cv2.destroyAllWindows()

# ================================
# REP VERDICT TABLE WITH BACS
# ================================
print("\nPUSHUP VERDICT TABLE")
print("====================================")
print("Rep No.\tVerdict\tBACS")

for i, (v, b) in enumerate(zip(rep_results, rep_bacs_scores), start=1):
    print(f"{i}\t{v}\t{b:.3f}")

print("====================================")
print(f"Total pushups counted: {pushup_count}")
print("Saved video: pushup_output.mp4")
