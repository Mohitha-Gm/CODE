import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ===============================
# CONFIG
# ===============================
FRAME_WINDOW = 24
BATCH_SIZE = 16
EPOCHS = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Running on device:", DEVICE)

VIDEO_DIRS = [
    r"C:\Users\Amma\Desktop\pushup-count\push-up",
    r"C:\Users\Amma\Desktop\pushup-count\Dataset"
]

OUTPUT_CSV = "test_predictions.csv"
DATASET_NPY = "curated_dataset.npz"

RULE_NAMES = ["C1","C2","C3","C4","C5","C6","ALL_GOOD"]

# ===============================
# GEOMETRY HELPERS
# ===============================
def angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
        return 0
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))

def horiz(p1, p2):
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    return abs(np.degrees(np.arctan2(dy, dx)))

# ===============================
# RULE ENGINE
# ===============================
def rule_engine(rep):
    SHA = rep[:,0]
    SEW = rep[:,1]
    EW  = rep[:,2]

    if not (np.mean(SHA) < 15 or np.mean(SHA) > 165): return 0
    if not (np.mean(EW) < 20): return 1
    if not (np.max(SEW) - np.min(SEW) > 30): return 2
    if not (abs(np.mean(EW) - 90) < 25): return 3
    if not (len(rep) == FRAME_WINDOW): return 4
    if not (abs(SEW[0] - SEW[-1]) > 5): return 5
    return 6

# ===============================
# VIDEO → REP FEATURES
# ===============================
def extract_rep_features(video_path):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()

    cap = cv2.VideoCapture(video_path)
    buffer, reps = [], []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks:
            continue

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

        buffer.append([SHA, SEW, EW])

        if len(buffer) == FRAME_WINDOW:
            reps.append(np.array(buffer))
            buffer = []

    cap.release()
    pose.close()
    return reps

# ===============================
# DATASET CURATION
# ===============================
X, y, meta = [], [], []

for vdir in VIDEO_DIRS:
    for vid in tqdm(os.listdir(vdir), desc=f"Processing {vdir}"):
        if not vid.endswith(".mp4"):
            continue

        reps = extract_rep_features(os.path.join(vdir, vid))

        for idx, rep in enumerate(reps):
            X.append(rep)
            y.append(rule_engine(rep))
            meta.append((vid, idx))

X = np.array(X)
y = np.array(y)

np.savez(DATASET_NPY, X=X, y=y)
print("Saved curated dataset:", DATASET_NPY)

# ===============================
# TORCH DATASET
# ===============================
class PushupDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]

X_tr, X_te, y_tr, y_te, meta_tr, meta_te = train_test_split(
    X, y, meta, test_size=0.3, random_state=42, stratify=y
)

train_loader = DataLoader(PushupDataset(X_tr, y_tr), BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(PushupDataset(X_te, y_te), BATCH_SIZE)

# ===============================
# MODEL
# ===============================
class RuleLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(3, 64, batch_first=True)
        self.fc = nn.Linear(64, 7)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

model = RuleLSTM().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# ===============================
# TRAIN
# ===============================
for e in range(EPOCHS):
    model.train()
    correct, total = 0, 0

    for x, yb in train_loader:
        x, yb = x.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()

        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)

    print(f"Epoch {e+1}: Train Acc = {correct/total:.3f}")

# ===============================
# TEST → CSV
# ===============================
model.eval()
rows = []

with torch.no_grad():
    idx = 0
    for x, _ in test_loader:
        x = x.to(DEVICE)
        preds = model(x).argmax(1).cpu().numpy()

        for p in preds:
            vid, ridx = meta_te[idx]
            rows.append([vid, ridx, p, RULE_NAMES[p]])
            idx += 1

df = pd.DataFrame(rows, columns=[
    "video_name", "rep_index", "predicted_class", "predicted_rule"
])

df.to_csv(OUTPUT_CSV, index=False)
print("Saved predictions:", OUTPUT_CSV)
