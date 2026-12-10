import os
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm

# ===============================
# CONFIG
# ===============================
FRAME_WINDOW = 24
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TEST_DIR = r"C:\Users\Amma\Desktop\CODE\Dataset_Curated\test"
MODEL_PATH = r"C:\Users\Amma\Desktop\CODE\models\pushup_gcnn_c7.pth"

OUTPUT_DIR = r"C:\Users\Amma\Desktop\CODE\test_outputs"
CSV_PATH   = r"C:\Users\Amma\Desktop\CODE\test_outputs\rep_results.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

UP_THRESHOLD = 160
DOWN_THRESHOLD = 110
MIN_FRAMES_IN_REP = 8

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
            nn.Linear(64 + 1, 64),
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
print("Loading model...")

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

model = TemporalGCN().to(DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.eval()

ideal_pose = checkpoint["ideal_pose"].to(DEVICE)
std_pose   = checkpoint["std_pose"].to(DEVICE)

print("Model loaded ✔")

# ===============================
# BACS
# ===============================
def compute_bacs(rep, ideal, std, w=torch.tensor([0.4,0.4,0.2]).to(DEVICE)):
    std = torch.maximum(std, torch.tensor(1e-6).to(DEVICE))
    dev = torch.abs(rep - ideal) / (2 * std)
    return 1.0 - torch.clamp(torch.mean(torch.sum(w * dev, dim=1)), 0, 1)

# ===============================
# FIND ALL VIDEOS
# ===============================
def get_all_test_videos(root):
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.endswith(".mp4"):
                paths.append(os.path.join(dirpath, f))
    return paths

# ===============================
# PROCESS VIDEO
# ===============================
def process_video(video_path):

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Failed to open:", video_path)
        return []

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(OUTPUT_DIR, os.path.basename(video_path))
    writer = cv2.VideoWriter(out_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (w, h)
    )

    if not writer.isOpened():
        print("VideoWriter failed:", out_path)
        return []

    pose = mp.solutions.pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)

    state = "UP"
    rep_buf = []
    rep_no = 0
    verdict = ""
    bacs_val = 0

    rep_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            avg = lambda a,b: ((a.x+b.x)/2, (a.y+b.y)/2, (a.z+b.z)/2)

            shoulder = avg(lm[11], lm[12])
            elbow    = avg(lm[13], lm[14])
            wrist    = avg(lm[15], lm[16])
            hip      = avg(lm[23], lm[24])
            ankle    = avg(lm[27], lm[28])

            SHA = angle(shoulder, hip, ankle)
            SEW = angle(shoulder, elbow, wrist)
            EW  = horiz(elbow, wrist)

            if state == "UP" and SEW <= DOWN_THRESHOLD:
                state = "DOWN"
                rep_buf = []

            elif state == "DOWN":
                rep_buf.append([SHA, SEW, EW])

                if SEW >= UP_THRESHOLD:
                    state = "UP"

                    if len(rep_buf) >= MIN_FRAMES_IN_REP:
                        rep_no += 1

                        rep_arr = resample_rep(np.array(rep_buf), FRAME_WINDOW)

                        sha = rep_arr[:,0]
                        bad_ratio = np.clip(
                            0.5*(np.mean(sha < C7_MIN_SHA)+np.mean(sha > C7_MAX_SHA)),
                            0,1
                        )

                        Xn = torch.tensor(rep_arr, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                        Xc7 = torch.tensor([bad_ratio], dtype=torch.float32).to(DEVICE)

                        with torch.no_grad():
                            logits = model(Xn, Xc7)
                            pred = logits.argmax(1).item()

                        verdict = "GOOD" if pred==1 else "BAD"
                        bacs_val = compute_bacs(Xn[0], ideal_pose, std_pose).item()

                        rep_results.append([
                            os.path.basename(video_path),
                            rep_no,
                            verdict,
                            round(bacs_val,3)
                        ])

                    rep_buf = []

        cv2.putText(frame, f"Rep: {rep_no}", (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255),2)

        cv2.putText(frame, f"Verdict: {verdict}", (20,80),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0,255,0) if verdict=="GOOD" else (0,0,255),2)

        cv2.putText(frame, f"BACS: {bacs_val:.3f}", (20,120),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255),2)

        writer.write(frame)

    cap.release()
    writer.release()
    pose.close()

    print("Saved:", out_path)
    return rep_results

# ===============================
# MAIN EXECUTION
# ===============================
if __name__ == "__main__":

    print("\nSearching for test videos...")

    video_paths = get_all_test_videos(TEST_DIR)
    print("Total test videos found:", len(video_paths))

    if len(video_paths) == 0:
        print("❌ No videos found in:", TEST_DIR)
        exit()

    all_results = []

    for vpath in tqdm(video_paths):
        all_results.extend(process_video(vpath))

    df = pd.DataFrame(all_results, columns=[
        "video_name",
        "rep_no",
        "verdict",
        "bacs"
    ])

    df.to_csv(CSV_PATH, index=False)

    print("\nCSV saved to:", CSV_PATH)
    print(df.head())
