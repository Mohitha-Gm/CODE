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
# STATE MACHINE PARAMS (MATCH FINAL)
# ===============================
UP_THRESHOLD = 155
DOWN_THRESHOLD = 138

# ===============================
# FEATURE HELPERS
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

# ===============================
# VIDEO → REP FEATURES (UPDATED)
# ===============================
def extract_rep_features(video_path):
    pose = mp.solutions.pose.Pose()
    cap = cv2.VideoCapture(video_path)

    state = "UP"
    reps = []

    rep_buf = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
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

        # ===============================
        # STATE MACHINE (SAME AS FINAL)
        # ===============================
        if state == "UP" and SEW <= DOWN_THRESHOLD:
            state = "DOWN"
            rep_buf = []

        elif state == "DOWN":
            rep_buf.append([SHA, SEW, EW])

            if SEW >= UP_THRESHOLD:
                state = "UP"

                if len(rep_buf) >= FRAME_WINDOW:
                    reps.append(np.array(rep_buf))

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

    X, y = [], []

    for video in tqdm(gt.video_name.unique(),
                      desc=f"Loading {os.path.basename(video_dir)}"):

        vpath = os.path.join(video_dir, video)
        if not os.path.exists(vpath):
            continue

        reps = extract_rep_features(vpath)
        labels = gt[gt.video_name == video].label.values

        for i in range(min(len(reps), len(labels))):
            X.append(reps[i])
            y.append(labels[i])

    return np.array(X), np.array(y, dtype=int)

X_train, y_train = load_split(TRAIN_DIR, TRAIN_GT)
X_test,  y_test  = load_split(TEST_DIR,  TEST_GT)

print("Train distribution:", np.bincount(y_train))
print("Test distribution :", np.bincount(y_test))

# ===============================
# BACS IDEAL POSE
# ===============================
ideal_pose = X_train[y_train == 1].reshape(-1, 3).mean(axis=0)
std_pose   = X_train[y_train == 1].reshape(-1, 3).std(axis=0)

def compute_bacs(rep, ideal, std, w=np.array([0.4, 0.4, 0.2])):
    std = np.maximum(std, 1e-6)
    dev = np.abs(rep - ideal) / (2 * std)
    return 1.0 - np.clip(np.mean(np.sum(w * dev, axis=1)), 0, 1)

# ===============================
# TORCH DATASET
# ===============================
class PushupDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

train_loader = DataLoader(
    PushupDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    PushupDataset(X_test, y_test),
    batch_size=BATCH_SIZE
)

# ===============================
# MODEL (UNCHANGED)
# ===============================
class InceptionBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, 16, 1)
        self.conv3 = nn.Conv1d(in_ch, 16, 3, padding=1)
        self.conv5 = nn.Conv1d(in_ch, 16, 5, padding=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        return torch.cat([
            self.relu(self.conv1(x)),
            self.relu(self.conv3(x)),
            self.relu(self.conv5(x))
        ], dim=1)

class InceptionLSTMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.incept = InceptionBlock(3)
        self.lstm = nn.LSTM(48, 64, batch_first=True)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.incept(x)
        x = x.permute(0, 2, 1)
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

model = InceptionLSTMNet().to(DEVICE)

# ===============================
# LOSS + OPTIMIZER
# ===============================
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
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

    for x, yb in train_loader:
        x, yb = x.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)

    print(f"Epoch {e+1}/{EPOCHS} | Train Acc: {correct/total:.3f}")

# ===============================
# EVALUATION (BACS-AWARE)
# ===============================
model.eval()
preds, labels = [], []
b_all, b_g, b_b = [], [], []

BACS_THRESHOLD = 0.40

with torch.no_grad():
    for x, yb in test_loader:
        logits = model(x.to(DEVICE))
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

        for i in range(len(x)):
            bacs = compute_bacs(x[i].numpy(), ideal_pose, std_pose)

            if bacs < BACS_THRESHOLD:
                pred = 0
            else:
                pred = int(probs[i] > 0.5)

            preds.append(pred)
            labels.append(yb[i].item())

            b_all.append(bacs)
            (b_g if yb[i] == 1 else b_b).append(bacs)

print("\nCONFUSION MATRIX")
print(confusion_matrix(labels, preds))

print("\nCLASSIFICATION REPORT")
print(classification_report(labels, preds, target_names=["BAD", "GOOD"]))

print("\nBACS")
print(f"Mean ALL : {np.mean(b_all):.3f}")
print(f"Mean GOOD: {np.mean(b_g):.3f}")
print(f"Mean BAD : {np.mean(b_b):.3f}")
