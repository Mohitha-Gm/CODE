import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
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

# ===============================
# STATE MACHINE (DATA-TUNED FROM YOUR LOGS)
# ===============================
UP_THRESHOLD = 160
DOWN_THRESHOLD = 110
MIN_FRAMES_IN_REP = 8

# C7 PARAMS (WIDER BODY LINE RANGE)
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
# VIDEO → REP FEATURES
# ===============================
def extract_rep_features(video_path):
    pose = mp.solutions.pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )
    cap = cv2.VideoCapture(video_path)

    state = "UP"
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

        if state == "UP" and SEW <= DOWN_THRESHOLD:
            state = "DOWN"
            rep_buf = []

        elif state == "DOWN":
            rep_buf.append([SHA, SEW, EW])

            if SEW >= UP_THRESHOLD:
                state = "UP"

                if len(rep_buf) >= MIN_FRAMES_IN_REP:
                    rep_arr = np.array(rep_buf)
                    rep_arr = resample_rep(rep_arr, FRAME_WINDOW)

                    sha = rep_arr[:, 0]

                    bad_ratio = np.clip(
                        0.5 * (
                            np.mean(sha < C7_MIN_SHA) +
                            np.mean(sha > C7_MAX_SHA)
                        ),
                        0, 1
                    )

                    reps.append({
                        "nodes": rep_arr,
                        "c7": bad_ratio
                    })

                rep_buf = []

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

    for video in tqdm(gt.video_name.unique(),
                      desc=f"Loading {os.path.basename(video_dir)}"):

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
Xn_test,  Xc7_test,  y_test  = load_split(TEST_DIR,  TEST_GT)

print("Train distribution:", torch.bincount(y_train))
print("Test distribution :", torch.bincount(y_test))

# ===============================
# BACS IDEAL POSE
# ===============================
ideal_pose = Xn_train[y_train == 1].reshape(-1, 3).mean(dim=0)
std_pose   = Xn_train[y_train == 1].reshape(-1, 3).std(dim=0)

def compute_bacs(rep, ideal, std, w=torch.tensor([0.4, 0.4, 0.2])):
    std = torch.maximum(std, torch.tensor(1e-6))
    dev = torch.abs(rep - ideal) / (2 * std)
    return 1.0 - torch.clamp(torch.mean(torch.sum(w * dev, dim=1)), 0, 1)

# ===============================
# DATASET
# ===============================
class PushupGraphDataset(Dataset):
    def __init__(self, Xn, Xc7, y):
        self.Xn = Xn
        self.Xc7 = Xc7
        self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.Xn[i], self.Xc7[i], self.y[i]

train_loader = DataLoader(
    PushupGraphDataset(Xn_train, Xc7_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    PushupGraphDataset(Xn_test, Xc7_test, y_test),
    batch_size=BATCH_SIZE
)

# ===============================
# GRAPH CNN (UNCHANGED)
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

# ===============================
# LOSS + OPTIMIZER
# ===============================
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
for e in range(EPOCHS):
    model.train()
    correct = total = 0

    for x, c7, yb in train_loader:
        x, c7, yb = x.to(DEVICE), c7.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out = model(x, c7)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)

    print(f"Epoch {e+1}/{EPOCHS} | Train Acc: {correct/total:.3f}")

# ===============================
# SAVE MODEL
# ===============================
SAVE_PATH = r"C:\Users\Amma\Desktop\CODE\models\pushup_gcnn_c7.pth"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

torch.save({
    "model_state": model.state_dict(),
    "ideal_pose": ideal_pose.cpu(),
    "std_pose": std_pose.cpu(),
}, SAVE_PATH)

print(f"\nModel saved to: {SAVE_PATH}")

# ===============================
# 🔹 EVALUATION + YOUR METRICS (FULLY RESTORED)
# ===============================
model.eval()
preds, labels = [], []
b_all, b_g, b_b = [], [], []

with torch.no_grad():
    for x, c7, yb in test_loader:
        x, c7 = x.to(DEVICE), c7.to(DEVICE)
        logits = model(x, c7)
        pred = logits.argmax(1)

        for i in range(len(x)):
            bacs = compute_bacs(x[i], ideal_pose, std_pose).item()

            preds.append(pred[i].item())
            labels.append(yb[i].item())
            b_all.append(bacs)
            (b_g if yb[i] == 1 else b_b).append(bacs)

print("\nCONFUSION MATRIX")
print(confusion_matrix(labels, preds))

print("\nCLASSIFICATION REPORT")
print(classification_report(labels, preds, target_names=["BAD", "GOOD"]))

print("\nBACS METRICS")
print(f"Mean ALL : {np.mean(b_all):.3f}")
print(f"Mean GOOD: {np.mean(b_g):.3f}")
print(f"Mean BAD : {np.mean(b_b):.3f}")
