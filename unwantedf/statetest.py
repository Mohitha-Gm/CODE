import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import torch
import os
import pandas as pd

# ================================
# CONFIG
# ================================
TEST_DIR = r"C:\Users\Amma\Desktop\CODE\Dataset_Curated\test"
FRAME_WINDOW = 24

# ================================
# BACS SETUP
# ================================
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
# HELPERS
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
# MEDIAPIPE
# ================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

# ================================
# RULE PARAMS
# ================================
EW_REF = 100
EW_THRESH = 20
ANGLE_VAR_THRESH = 5

C1_MIN = 140
C1_MAX = 200

UP_THRESHOLD = 155
DOWN_THRESHOLD = 138

# ================================
# PROCESS VIDEO FUNCTION
# ================================
def process_video(video_path):

    cap = cv2.VideoCapture(video_path)

    sew_hist = deque(maxlen=FRAME_WINDOW)
    ew_hist = deque(maxlen=FRAME_WINDOW)

    state = "UP"
    pushup_count = 0
    rep_form_ok = True

    rep_results = []
    rep_bacs_scores = []
    rep_buffer = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        form = "GOOD"

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            def avg(a, b):
                return ((a.x + b.x)/2,
                        (a.y + b.y)/2,
                        (a.z + b.z)/2)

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

            if state == "DOWN":
                rep_buffer.append([SHA, SEW, EW])

            if not (C1_MIN <= SHA <= C1_MAX):
                form = "BAD"

            if len(sew_hist) == FRAME_WINDOW:
                mean_EW = np.mean(ew_hist)
                diff = (
                    abs(sew_hist[0]  - sew_hist[11]) +
                    abs(sew_hist[11] - sew_hist[23])
                ) / 2

                if abs(mean_EW - EW_REF) < EW_THRESH:
                    form = "BAD"

                if diff <= ANGLE_VAR_THRESH:
                    form = "BAD"

            if form == "BAD":
                rep_form_ok = False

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

                verdict = "GOOD" if rep_form_ok else "BAD"

                rep_results.append(verdict)
                rep_bacs_scores.append(bacs)

                if rep_form_ok:
                    pushup_count += 1

    cap.release()

    return rep_results, rep_bacs_scores, pushup_count

# ================================
# RUN ON ALL TEST VIDEOS
# ================================
results = []

video_list = [
    f for f in os.listdir(TEST_DIR)
    if f.endswith(".mp4") or f.endswith(".avi") or f.endswith(".mov")
]

for video in video_list:
    print(f"Processing: {video}")
    path = os.path.join(TEST_DIR, video)

    rep_results, rep_bacs_scores, count = process_video(path)

    for i, (v, b) in enumerate(zip(rep_results, rep_bacs_scores), 1):
        results.append({
            "video_name": video,
            "rep_no": i,
            "verdict": v,
            "bacs": round(b, 3)
        })

    print(f"Reps detected: {count}")

# ================================
# SAVE RESULTS
# ================================
df = pd.DataFrame(results)
df.to_csv("test_predictions.csv", index=False)

print("\nSaved: test_predictions.csv")
