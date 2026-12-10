import cv2
import mediapipe as mp
import numpy as np
import torch
import os
import pandas as pd

# ================================
# INPUT / OUTPUT PATHS
# ================================
INPUT_FOLDER = r"C:\Users\Amma\Desktop\CODE\train_bad"
OUTPUT_FOLDER = r"C:\Users\Amma\Desktop\CODE\train_bad_outputs_tweak"
OUTPUT_VIDEOS = os.path.join(OUTPUT_FOLDER, "videos")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_VIDEOS, exist_ok=True)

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
# Helper functions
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
# Pose Setup
# ================================
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# ================================
# CSV STORAGE
# ================================
rep_rows = []
video_summary = []

# ================================
# VIDEO LOOP
# ================================
video_files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(('.mp4','.mov','.avi','.mkv'))]

for video in video_files:

    print(f"Processing: {video}")

    cap = cv2.VideoCapture(os.path.join(INPUT_FOLDER, video))

    w = int(cap.get(3))
    h = int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out_path = os.path.join(OUTPUT_VIDEOS, video.replace(".mp4","_output.mp4"))

    out = cv2.VideoWriter(out_path,
                          cv2.VideoWriter_fourcc(*"mp4v"),
                          fps,
                          (w, h))

    pose = mp_pose.Pose(min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)

    state = "UP"
    pushup_count = 0
    rep_form_ok = True

    rep_results = []
    rep_bacs_scores = []
    rep_buffer = []

    violation_count = 0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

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

            # ================= DOWN PHASE =================
            if state == "DOWN":
                rep_buffer.append([SHA, SEW, EW])
                frame_count += 1

                plank_dev = point_line_distance(hip, shoulder, ankle)
                lumbar_angle = calculate_angle(shoulder, hip, knee)
                neck_angle   = calculate_angle(ear, shoulder, hip)

                posture_bad = False

                if plank_dev > 0.09:
                    posture_bad = True
                if lumbar_angle < 140:
                    posture_bad = True
                if neck_angle < 120:
                    posture_bad = True

                if posture_bad:
                    violation_count += 1

            # ================= STATE MACHINE =================
            if state == "UP" and SEW <= 138:
                state = "DOWN"
                rep_form_ok = True
                rep_buffer = []
                violation_count = 0
                frame_count = 0

            elif state == "DOWN" and SEW >= 155:
                state = "UP"

                violation_ratio = violation_count / max(frame_count, 1)

                if violation_ratio > 0.35:
                    rep_form_ok = False

                if len(rep_buffer) >= 5:
                    rep_arr = np.array(rep_buffer)
                    rep_arr = resample_rep(rep_arr, FRAME_WINDOW)
                    bacs = compute_bacs(rep_arr)
                else:
                    bacs = 0.0

                rep_bacs_scores.append(bacs)

                if rep_form_ok:
                    pushup_count += 1

                verdict = "GOOD" if rep_form_ok else "BAD"
                rep_results.append(verdict)

                rep_rows.append({
                    "video": video,
                    "rep_no": len(rep_results),
                    "verdict": verdict,
                    "bacs": bacs
                })

        mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        out.write(frame)

    cap.release()
    out.release()

    video_summary.append({
        "video": video,
        "total_reps": len(rep_results),
        "good_reps": rep_results.count("GOOD"),
        "bad_reps": rep_results.count("BAD")
    })

# ================================
# SAVE CSVs
# ================================
pd.DataFrame(rep_rows).to_csv(os.path.join(OUTPUT_FOLDER, "rep_metrics_tweak_bad.csv"), index=False)
pd.DataFrame(video_summary).to_csv(os.path.join(OUTPUT_FOLDER, "video_summary_tweak_bad.csv"), index=False)

print("\nDone ✔")
print("Outputs saved in:", OUTPUT_FOLDER)