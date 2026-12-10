import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

# ===============================
# CONFIG
# ===============================
FRAME_WINDOW = 24
BATCH_SIZE = 16
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

BASE_DIR = r"C:\Users\Amma\Desktop\CODE\Dataset_Curated"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

TRAIN_GT = os.path.join(TRAIN_DIR, "groundtruth_train.csv")
TEST_GT  = os.path.join(TEST_DIR,  "groundtruth_test.csv")

EXPORT_DIR = r"C:\Users\Amma\Desktop\CODE\TestOutputs"
REP_DIR = os.path.join(EXPORT_DIR, "reps")
os.makedirs(REP_DIR, exist_ok=True)

# ===============================
# STATE MACHINE PARAMS
# ===============================
UP_THRESHOLD = 160
DOWN_THRESHOLD = 110
MIN_FRAMES_IN_REP = 8
UP_DROP = 0.02
DOWN_DROP = 0.08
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
# FEATURE EXTRACTION
# ===============================
def extract_rep_features(video_path):

    pose = mp.solutions.pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )
    cap = cv2.VideoCapture(video_path)

    state_side = "UP"
    state_front = "UP"
    reps = []
    rep_buf = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if not res.pose_landmarks:
            continue

        lm = res.pose_landmarks.landmark
        avg = lambda a, b: ((a.x+b.x)/2, (a.y+b.y)/2, (a.z+b.z)/2)

        shoulder = avg(lm[11], lm[12])
        elbow    = avg(lm[13], lm[14])
        wrist    = avg(lm[15], lm[16])
        hip      = avg(lm[23], lm[24])
        ankle    = avg(lm[27], lm[28])

        SHA = angle(shoulder, hip, ankle)
        SEW = angle(shoulder, elbow, wrist)
        EW  = horiz(elbow, wrist)
        elbow_drop = elbow[1] - shoulder[1]

        if state_side == "UP" and SEW <= DOWN_THRESHOLD:
            state_side = "DOWN"
            rep_buf = []

        elif state_side == "DOWN":
            rep_buf.append([SHA, SEW, EW])

            if SEW >= UP_THRESHOLD:
                state_side = "UP"
                if len(rep_buf) >= MIN_FRAMES_IN_REP:
                    rep_arr = resample_rep(np.array(rep_buf), FRAME_WINDOW)
                    sha = rep_arr[:, 0]
                    bad_ratio = np.clip(
                        0.5*(np.mean(sha < C7_MIN_SHA)+np.mean(sha > C7_MAX_SHA)),
                        0,1
                    )
                    reps.append({"nodes":rep_arr,"c7":bad_ratio})
                rep_buf=[]

        if state_front == "UP" and elbow_drop >= DOWN_DROP:
            state_front = "DOWN"

        elif state_front == "DOWN":
            rep_buf.append([SHA, SEW, EW])

            if elbow_drop <= UP_DROP:
                state_front = "UP"
                if len(rep_buf) >= MIN_FRAMES_IN_REP:
                    rep_arr = resample_rep(np.array(rep_buf), FRAME_WINDOW)
                    sha = rep_arr[:, 0]
                    bad_ratio = np.clip(
                        0.5*(np.mean(sha < C7_MIN_SHA)+np.mean(sha > C7_MAX_SHA)),
                        0,1
                    )
                    reps.append({"nodes":rep_arr,"c7":bad_ratio})
                rep_buf=[]

    cap.release()
    pose.close()
    return reps

# ===============================
# LOAD DATASET
# ===============================
def load_split(video_dir, gt_path):
    gt = pd.read_csv(gt_path)
    gt["label"] = (gt["verdict"] == "GOOD").astype(int)

    Xn, Xc7, y = [], [], []

    for video in tqdm(gt.video_name.unique()):
        vpath = os.path.join(video_dir, video)
        if not os.path.exists(vpath):
            continue

        reps = extract_rep_features(vpath)
        labels = gt[gt.video_name == video].label.values

        for i in range(min(len(reps), len(labels))):
            Xn.append(reps[i]["nodes"])
            Xc7.append(reps[i]["c7"])
            y.append(labels[i])

    return (
        torch.tensor(np.array(Xn), dtype=torch.float32),
        torch.tensor(np.array(Xc7), dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )

Xn_train, Xc7_train, y_train = load_split(TRAIN_DIR, TRAIN_GT)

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

model = TemporalGCN().to(DEVICE)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train.numpy()),
    y=y_train.numpy()
)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights).float().to(DEVICE)
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ===============================
# TRAIN
# ===============================
train_loader = DataLoader(
    list(zip(Xn_train, Xc7_train, y_train)),
    batch_size=BATCH_SIZE,
    shuffle=True
)

for e in range(EPOCHS):
    model.train()
    for x, c7, yb in train_loader:
        x, c7, yb = x.to(DEVICE), c7.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x, c7), yb)
        loss.backward()
        optimizer.step()

# ===============================
# EXPORT TEST REPS
# ===============================
results = []
model.eval()

gt = pd.read_csv(TEST_GT)

with torch.no_grad():

    for video in tqdm(gt.video_name.unique(), desc="Exporting Test Reps"):

        vpath = os.path.join(TEST_DIR, video)
        if not os.path.exists(vpath):
            continue

        reps = extract_rep_features(vpath)

        for i, rep in enumerate(reps):

            nodes = torch.tensor(rep["nodes"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            c7    = torch.tensor([rep["c7"]], dtype=torch.float32).to(DEVICE)

            logits = model(nodes, c7)
            pred = logits.argmax(1).item()
            label_name = "GOOD" if pred == 1 else "BAD"

            rep_filename = f"{os.path.splitext(video)[0]}_rep_{i+1:02d}.npy"
            np.save(os.path.join(REP_DIR, rep_filename), rep["nodes"])

            results.append({
                "video": video,
                "rep_number": i+1,
                "prediction": label_name,
                "c7_score": float(rep["c7"])
            })

pd.DataFrame(results).to_csv(
    os.path.join(EXPORT_DIR, "rep_predictions.csv"),
    index=False
)

print("✅ Test reps exported.")
