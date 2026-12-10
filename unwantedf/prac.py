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
import matplotlib.pyplot as plt
import seaborn as sns

from torch_geometric.nn import GCNConv

# ===============================
# CONFIG
# ===============================
FRAME_WINDOW = 24
BATCH_SIZE = 16
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)
print("CUDA Available:", torch.cuda.is_available())

torch.backends.cudnn.benchmark = True

BASE_DIR = r"C:\Users\Amma\Desktop\CODE\Dataset_Curated"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")

TRAIN_GT = os.path.join(TRAIN_DIR, "groundtruth_train.csv")
TEST_GT  = os.path.join(TEST_DIR,  "groundtruth_test.csv")

# ===============================
# SKELETON GRAPH
# ===============================
edge_index = torch.tensor([
    [0, 1], [1, 0],
    [1, 2], [2, 1],
    [0, 3], [3, 0],
    [3, 4], [4, 3],
], dtype=torch.long).t().contiguous()

# ===============================
# RESAMPLE
# ===============================
def resample_rep(rep, target_len):
    idx = np.linspace(0, len(rep) - 1, target_len)
    idx = np.round(idx).astype(int)
    return rep[idx]

# ===============================
# EXTRACT JOINT GRAPHS
# ===============================
def extract_rep_features(video_path):

    pose = mp.solutions.pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    cap = cv2.VideoCapture(video_path)
    reps, rep_buf = [], []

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

        rep_buf.append([
            shoulder,
            elbow,
            wrist,
            hip,
            ankle
        ])

        if len(rep_buf) >= FRAME_WINDOW:
            rep_arr = np.array(rep_buf)
            rep_arr = resample_rep(rep_arr, FRAME_WINDOW)
            reps.append(rep_arr)
            rep_buf = []

    cap.release()
    pose.close()
    return reps

# ===============================
# LOAD DATA
# ===============================
def load_split(video_dir, gt_path):

    gt = pd.read_csv(gt_path)
    gt["label"] = (gt["verdict"] == "GOOD").astype(int)

    Xn, y = [], []

    for video in tqdm(gt.video_name.unique(),
                      desc=f"Loading {os.path.basename(video_dir)}"):

        vpath = os.path.join(video_dir, video)
        if not os.path.exists(vpath):
            continue

        reps = extract_rep_features(vpath)
        labels = gt[gt.video_name == video].label.values

        for i in range(min(len(reps), len(labels))):
            Xn.append(reps[i])
            y.append(labels[i])

    return (
        torch.tensor(np.array(Xn), dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )

X_train, y_train = load_split(TRAIN_DIR, TRAIN_GT)
X_test,  y_test  = load_split(TEST_DIR,  TEST_GT)

print("Train distribution:", torch.bincount(y_train))
print("Test distribution :", torch.bincount(y_test))

# ===============================
# DATASET
# ===============================
class PushupGraphDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.X[i], self.y[i]

train_loader = DataLoader(
    PushupGraphDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    PushupGraphDataset(X_test, y_test),
    batch_size=BATCH_SIZE
)

# ===============================
# GPU OPTIMIZED ST-GCN
# ===============================
class SpatialTemporalGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gcn1 = GCNConv(3, 32)
        self.gcn2 = GCNConv(32, 64)

        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        # x shape: (B, T, N, F)
        B, T, N, F = x.shape

        x = x.view(B * T, N, F)
        x = x.to(DEVICE)

        edge = edge_index.to(DEVICE)

        # Build batched edges
        edge_list = []
        for i in range(B * T):
            edge_list.append(edge + i * N)
        edge_batch = torch.cat(edge_list, dim=1)

        x = x.reshape(B * T * N, F)

        h = torch.relu(self.gcn1(x, edge_batch))
        h = torch.relu(self.gcn2(h, edge_batch))

        h = h.view(B * T, N, -1)
        h = h.mean(dim=1)
        h = h.view(B, T, -1)
        h = h.mean(dim=1)

        return self.fc(h)

model = SpatialTemporalGCN().to(DEVICE)
print("Model running on:", next(model.parameters()).device)

# ===============================
# LOSS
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
# SAVE MODEL
# ===============================
SAVE_PATH = r"C:\Users\Amma\Desktop\CODE\models\pushup_stgcn_gpu.pth"
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

torch.save(model.state_dict(), SAVE_PATH)
print("\nModel saved.")

# ===============================
# EVALUATION
# ===============================
model.eval()
preds, labels = [], []

with torch.no_grad():
    for x, yb in test_loader:
        x = x.to(DEVICE)
        logits = model(x)
        pred = logits.argmax(1)

        preds.extend(pred.cpu().numpy())
        labels.extend(yb.numpy())

print("\nCONFUSION MATRIX")
cm = confusion_matrix(labels, preds)
print(cm)

print("\nCLASSIFICATION REPORT")
print(classification_report(labels, preds, target_names=["BAD", "GOOD"]))

plt.figure(figsize=(5,4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["BAD", "GOOD"],
    yticklabels=["BAD", "GOOD"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("GPU ST-GCN Confusion Matrix")
plt.tight_layout()
plt.show()
