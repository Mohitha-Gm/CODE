import os
import random

# ===============================
# CONFIG
# ===============================
DATASET_DIR = r"C:\Users\Amma\Desktop\CODE\Dataset"
OUTPUT_DIR = r"C:\Users\Amma\Desktop\CODE\splits"

TRAIN_RATIO = 0.70
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(RANDOM_SEED)

# ===============================
# LOAD VIDEOS
# ===============================
videos = [
    v for v in os.listdir(DATASET_DIR)
    if v.lower().endswith((".mp4", ".avi", ".mov"))
]

videos.sort()
random.shuffle(videos)

total = len(videos)
train_count = int(total * TRAIN_RATIO)

train_videos = videos[:train_count]
test_videos  = videos[train_count:]

# ===============================
# SAVE SPLITS
# ===============================
train_path = os.path.join(OUTPUT_DIR, "train_videos.txt")
test_path  = os.path.join(OUTPUT_DIR, "test_videos.txt")

with open(train_path, "w") as f:
    f.write("\n".join(train_videos))

with open(test_path, "w") as f:
    f.write("\n".join(test_videos))

# ===============================
# REPORT
# ===============================
print("✅ VIDEO-LEVEL SPLIT DONE")
print(f"Total videos : {total}")
print(f"Train videos : {len(train_videos)}")
print(f"Test videos  : {len(test_videos)}")
print("\nSaved files:")
print(train_path)
print(test_path)