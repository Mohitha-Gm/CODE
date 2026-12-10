import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

# ===============================
# CONFIG
# ===============================
FRAME_WINDOW = 24
BATCH_SIZE = 16
EPOCHS = 10
DATASET_SAVE_PATH = "curated_pushup_dataset.npz"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

VIDEO_DIRS = [
    r"C:\Users\Amma\Desktop\pushup-count\push-up",
    r"C:\Users\Amma\Desktop\pushup-count\Dataset"
]

GT_PATHS = [
    r"C:\Users\Amma\Desktop\pushup-count\groundtruth1.csv",
    r"C:\Users\Amma\Desktop\pushup-count\groundtruth.csv"
]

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
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    return abs(np.degrees(np.arctan2(dy, dx)))

# ===============================
# VIDEO → REP FEATURE EXTRACTION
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
        avg = lambda a, b: ((a.x+b.x)/2, (a.y+b.y)/2, (a.z+b.z)/2)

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
# LOAD + MERGE GROUND TRUTH
# ===============================
gt = pd.concat([pd.read_csv(p) for p in GT_PATHS], ignore_index=True)
gt["label"] = (gt["verdict"] == "GOOD").astype(int)

# ===============================
# DATASET CURATION
# ===============================
X, y = [], []

for video_name in tqdm(gt.video_name.unique(), desc="Processing videos"):
    for vdir in VIDEO_DIRS:
        vpath = os.path.join(vdir, video_name)
        if os.path.exists(vpath):
            reps = extract_rep_features(vpath)
            labels = gt[gt.video_name == video_name].label.values

            for i in range(min(len(reps), len(labels))):
                X.append(reps[i])
                y.append(labels[i])
            break

X = np.array(X)
y = np.array(y, dtype=int)  # ✅ CAST TO INT TO AVOID np.bincount ERRORS

print("Original dataset:", np.bincount(y))

# ===============================
# TEMPORAL AUGMENTATION (ONLY BAD)
# ===============================
def augment_sequence(seq):
    T, F = seq.shape

    # Gaussian noise
    seq = seq + np.random.normal(0, 1.5, size=seq.shape)

    # Time warp
    warp = np.random.uniform(0.85, 1.15)
    idx = np.linspace(0, T-1, int(T*warp))
    idx = np.clip(idx, 0, T-1)

    warped = np.zeros((len(idx), F))
    for f in range(F):
        warped[:, f] = np.interp(idx, np.arange(T), seq[:, f])

    # Resize back to T
    final = np.zeros((T, F))
    for f in range(F):
        final[:, f] = np.interp(
            np.linspace(0, len(warped)-1, T),
            np.arange(len(warped)),
            warped[:, f]
        )
    return final

def balance_dataset(X, y):
    X_good = X[y == 1]
    X_bad  = X[y == 0]

    needed = len(X_good) - len(X_bad)
    augmented = []

    for _ in range(max(0, needed)):
        idx = np.random.randint(len(X_bad))
        augmented.append(augment_sequence(X_bad[idx]))

    if augmented:
        X = np.concatenate([X, np.array(augmented)])
        y = np.concatenate([y, np.zeros(len(augmented), dtype=int)])

    return X, y

X, y = balance_dataset(X, y)
print("Balanced dataset:", np.bincount(y))

np.savez(DATASET_SAVE_PATH, X=X, y=y)
data = np.load(DATASET_SAVE_PATH)
X, y = data["X"], data["y"]
y = y.astype(int)  # ✅ Ensure integer again

# ===============================
# LEARN IDEAL BIOMECHANICS (BACS)
# ===============================
good_reps = X[y == 1]
ideal_pose = good_reps.reshape(-1, 3).mean(axis=0)
std_pose   = good_reps.reshape(-1, 3).std(axis=0)

# ===============================
# BACS FUNCTION
# ===============================
def compute_bacs_lstm(rep_seq, ideal_pose, std_pose,
                      weights=np.array([0.4, 0.4, 0.2])):
    std_pose = np.maximum(std_pose, 1e-6)
    deviation = np.abs(rep_seq - ideal_pose)
    norm_dev = deviation / (2 * std_pose)
    frame_error = np.sum(weights * norm_dev, axis=1)
    return 1.0 - np.clip(np.mean(frame_error), 0, 1)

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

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
# CLASS WEIGHTS
# ===============================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

# ===============================
# MODEL
# ===============================
class LSTMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=64, batch_first=True)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

model = LSTMNet().to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ===============================
# TRAIN
# ===============================
for epoch in range(EPOCHS):
    model.train()
    correct, total = 0, 0

    for x, yb in train_loader:
        x, yb = x.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        correct += (out.argmax(1) == yb).sum().item()
        total += len(yb)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Acc: {correct/total:.3f}")

# ===============================
# TEST + BACS
# ===============================
model.eval()
all_preds, all_labels = [], []
bacs_all, bacs_good, bacs_bad = [], [], []

with torch.no_grad():
    for x, yb in test_loader:
        x = x.to(DEVICE)
        out = model(x)
        preds = out.argmax(1).cpu().numpy()

        for i in range(len(x)):
            bacs = compute_bacs_lstm(
                x[i].cpu().numpy(), ideal_pose, std_pose
            )
            bacs_all.append(bacs)
            (bacs_good if yb[i] == 1 else bacs_bad).append(bacs)

        all_preds.extend(preds)
        all_labels.extend(yb.numpy())

print("\nCONFUSION MATRIX")
print(confusion_matrix(all_labels, all_preds))

print("\nCLASSIFICATION REPORT")
print(classification_report(all_labels, all_preds, target_names=["BAD", "GOOD"]))

print("\nBACS")
print(f"Mean ALL : {np.mean(bacs_all):.3f}")
print(f"Mean GOOD: {np.mean(bacs_good):.3f}")
print(f"Mean BAD : {np.mean(bacs_bad):.3f}")
