import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import os
from collections import deque

# ===============================
# CONFIG
# ===============================
FRAME_WINDOW = 24
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = r"C:\Users\Amma\Desktop\CODE\models\pushup_gcnn_c7.pth"
VIDEO_PATH = r"C:\Users\Amma\Desktop\CODE\Inference_Videos\vd_3.mp4"

input_dir, input_file = os.path.split(VIDEO_PATH)
OUTPUT_VIDEO = os.path.join(input_dir, "inf_" + input_file)

# --- THRESHOLDS ---
UP_THRESHOLD = 160
DOWN_THRESHOLD = 110
MIN_FRAMES_IN_REP = 8
UP_CONFIRM_FRAMES = 6

# === INFERENCE MARGINS (keeps good reps good) ===
GOOD_MARGIN = 0.42
BAD_MARGIN  = 0.30
PROB_SMOOTH = 5

# C7 bounds
C7_MIN_SHA = 140
C7_MAX_SHA = 180

# ===============================
# HELPERS
# ===============================
def angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
        return 0
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))

def horiz(p1, p2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    return abs(np.degrees(np.arctan2(dy, dx)))

def resample_rep(rep, target_len):
    idx = np.linspace(0, len(rep) - 1, target_len)
    idx = np.round(idx).astype(int)
    return rep[idx]

# ===============================
# MODEL
# ===============================
class TemporalGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gcn1 = nn.Linear(3, 32)
        self.gcn2 = nn.Linear(32, 64)
        self.fc = nn.Sequential(
            nn.Linear(65, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x, c7):
        h = torch.relu(self.gcn1(x))
        h = torch.relu(self.gcn2(h))
        h = h.mean(dim=1)
        h = torch.cat([h, c7.unsqueeze(1)], dim=1)
        return self.fc(h)

# ===============================
# LOAD MODEL
# ===============================
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

model = TemporalGCN().to(DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.eval()

ideal_pose = checkpoint["ideal_pose"].to(DEVICE)
std_pose = checkpoint["std_pose"].to(DEVICE)

def compute_bacs(rep, ideal, std, w=torch.tensor([0.4, 0.4, 0.2])):
    std = torch.maximum(std, torch.tensor(1e-6).to(std.device))
    dev = torch.abs(rep - ideal) / (2 * std)
    return 1.0 - torch.clamp(
        torch.mean(torch.sum(w.to(rep.device) * dev, dim=1)),
        0, 1
    )

# =====================================================
# MAIN FUNCTION
# =====================================================
def extract_reps_and_save(video_path, output_path):

    pose = mp.solutions.pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h)
    )

    state = "UP"
    rep_buf = []
    rep_count = 0
    last_verdict = "WAITING"
    up_confirm = 0
    prob_history = deque(maxlen=PROB_SMOOTH)

    def classify_rep(rep_buf):
        rep_arr = resample_rep(np.array(rep_buf), FRAME_WINDOW)

        x = (
            torch.tensor(rep_arr, dtype=torch.float32)
            .unsqueeze(0)
            .to(DEVICE)
        )

        sha = rep_arr[:, 0]
        c7 = np.clip(
            0.5 * (
                np.mean(sha < C7_MIN_SHA) +
                np.mean(sha > C7_MAX_SHA)
            ),
            0, 1
        )
        c7 = torch.tensor([c7], dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            logits = model(x, c7)
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            bacs = compute_bacs(x[0], ideal_pose, std_pose).item()

        prob_history.append(prob)
        smooth_prob = float(np.mean(prob_history))

        if smooth_prob >= GOOD_MARGIN:
            verdict = "GOOD"
        else:
            verdict = "BAD"

        return smooth_prob, bacs, verdict

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            avg = lambda a, b: ((a.x + b.x) / 2,
                                (a.y + b.y) / 2,
                                (a.z + b.z) / 2)

            shoulder = avg(lm[11], lm[12])
            elbow = avg(lm[13], lm[14])
            wrist = avg(lm[15], lm[16])
            hip = avg(lm[23], lm[24])
            ankle = avg(lm[27], lm[28])

            SHA = angle(shoulder, hip, ankle)
            SEW = angle(shoulder, elbow, wrist)
            EW  = horiz(elbow, wrist)

            if state == "UP" and SEW <= DOWN_THRESHOLD:
                state = "DOWN"
                rep_buf = []
                up_confirm = 0

            elif state == "DOWN":
                # ✅ RESTORED CORRECT FEATURES
                rep_buf.append([SHA, SEW, EW])

                if SEW >= UP_THRESHOLD:
                    state = "UP"
                    up_confirm = 1

            if state == "UP" and len(rep_buf) >= MIN_FRAMES_IN_REP:
                up_confirm += 1

                if up_confirm == UP_CONFIRM_FRAMES:

                    smooth_prob, bacs, verdict = classify_rep(rep_buf)

                    rep_count += 1
                    last_verdict = verdict

                    print(
                        f"Rep {rep_count:02d} | "
                        f"P(GOOD): {smooth_prob:.3f} | "
                        f"BACS: {bacs:.3f} | "
                        f"Verdict: {verdict}"
                    )

                    rep_buf = []
                    up_confirm = 0
                    prob_history.clear()

        cv2.putText(
            frame,
            f"Reps: {rep_count}",
            (40, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
        )

        color = (0, 255, 0) if last_verdict == "GOOD" else (0, 0, 255)

        cv2.putText(
            frame,
            last_verdict,
            (40, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            color,
            4,
        )

        out.write(frame)

    cap.release()
    out.release()
    pose.close()
    print(f"\nSaved video to: {output_path}")

# ===============================
# RUN
# ===============================
print(f"\nInput  : {VIDEO_PATH}")
print(f"Output : {OUTPUT_VIDEO}\n")

extract_reps_and_save(VIDEO_PATH, OUTPUT_VIDEO)
