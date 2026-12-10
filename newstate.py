import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import torch

# ================================
# BACS SETUP
# ================================
FRAME_WINDOW = 24
ideal_pose = torch.tensor([160.0, 90.0, 100.0])
std_pose   = torch.tensor([15.0, 20.0, 25.0])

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

def point_line_distance(point, line_start, line_end):
    point = np.array(point[:2])
    line_start = np.array(line_start[:2])
    line_end = np.array(line_end[:2])
    if np.linalg.norm(line_end - line_start) == 0:
        return 0
    return np.abs(np.cross(line_end - line_start, line_start - point)) / np.linalg.norm(line_end - line_start)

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
cap = cv2.VideoCapture(r"C:\Users\Amma\Desktop\CODE\Inference_Videos\vd_3.mp4")

w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter("pushup_output.mp4",
                      cv2.VideoWriter_fourcc(*"mp4v"),
                      fps,
                      (w, h))

# ================================
# RELAXED CORE THRESHOLDS
# ================================
HIP_DROP_THRESH = 0.08
HIP_RISE_THRESH = 0.08
PLANK_DEV_THRESH = 0.07
LUMBAR_MIN = 145
NECK_MIN = 125

C1_MIN = 140
C1_MAX = 200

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
        ear      = avg(lm[7], lm[8])
        knee     = avg(lm[25], lm[26])

        SHA = calculate_angle(shoulder, hip, ankle)
        SEW = calculate_angle(shoulder, elbow, wrist)
        EW  = angle_from_horizontal(elbow, wrist)

        if state == "DOWN":
            rep_buffer.append([SHA, SEW, EW])

        plank_dev = point_line_distance(hip, shoulder, ankle)
        hip_offset = hip[1] - ((shoulder[1] + ankle[1]) / 2)
        lumbar_angle = calculate_angle(shoulder, hip, knee)
        neck_angle   = calculate_angle(ear, shoulder, hip)

        if not (C1_MIN <= SHA <= C1_MAX):
            form = "BAD"
            warnings.append("C1 FAIL")

        if plank_dev > PLANK_DEV_THRESH:
            form = "BAD"
            warnings.append("PLANK BREAK")

        # HIP TOLERANCE
        if hip_offset > HIP_DROP_THRESH:
            if hip_offset > HIP_DROP_THRESH * 1.5:
                form = "BAD"
            warnings.append("HIP DROP")

        elif hip_offset < -HIP_RISE_THRESH:
            if hip_offset < -HIP_RISE_THRESH * 1.5:
                form = "BAD"
            warnings.append("HIP PIKE")

        if lumbar_angle < LUMBAR_MIN:
            form = "BAD"
            warnings.append("LUMBAR SAG")

        if neck_angle < NECK_MIN:
            form = "BAD"
            warnings.append("NECK FORWARD")

        if form == "BAD":
            rep_form_ok = False

        # STATE MACHINE
        if state == "UP" and SEW <= DOWN_THRESHOLD:
            state = "DOWN"
            rep_form_ok = True
            rep_buffer = []

        elif state == "DOWN" and SEW >= UP_THRESHOLD:
            state = "UP"

            if len(rep_buffer) >= 5:
                rep_arr = np.array(rep_buffer)
                rep_arr = resample_rep(rep_arr, FRAME_WINDOW)
                bacs = compute_bacs(rep_arr)
            else:
                bacs = 0.0

            rep_bacs_scores.append(bacs)

            if rep_form_ok:
                pushup_count += 1

            rep_results.append("GOOD" if rep_form_ok else "BAD")

        # ================= VISUALS =================
        y_warn = 40
        for w_text in warnings:
            cv2.putText(frame, w_text, (20, y_warn),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            y_warn += 25

        # LAST BACS
        if len(rep_bacs_scores) > 0:
            cv2.putText(frame, f"Last Rep BACS: {rep_bacs_scores[-1]:.2f}",
                        (20, y_warn+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0),2)

        # REP HISTORY DISPLAY
        y_rep = 40
        for i in range(max(0, len(rep_results)-3), len(rep_results)):
            cv2.putText(frame, f"Rep {i+1}: {rep_results[i]}",
                        (w-250, y_rep),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,0) if rep_results[i]=="GOOD" else (0,0,255),
                        2)
            y_rep += 30

        mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.putText(frame, f"Pushups: {pushup_count}", (20, h-30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

    cv2.putText(frame, f"State: {state}", (350, h-30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 3)

    cv2.putText(frame, f"Form: {form}", (550, h-30),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0) if form=="GOOD" else (0,0,255), 3)

    frame_idx += 1
    out.write(frame)

    cv2.imshow("Pushup Validator", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("\nPUSHUP VERDICT TABLE")
print("====================================")
print("Rep No.\tVerdict\tBACS")

for i, (v, b) in enumerate(zip(rep_results, rep_bacs_scores), start=1):
    print(f"{i}\t{v}\t{b:.3f}")

print("====================================")
print(f"Total pushups counted: {pushup_count}")
print("Saved video: pushup_output.mp4")
