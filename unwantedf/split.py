import pandas as pd

# ===============================
# PATHS
# ===============================
GROUNDTRUTH_PATH = r"C:\Users\Amma\Desktop\CODE\groundtruth.csv"
TRAIN_VIDEOS_PATH = r"C:\Users\Amma\Desktop\CODE\splits\train_videos.txt"
TEST_VIDEOS_PATH  = r"C:\Users\Amma\Desktop\CODE\splits\test_videos.txt"

OUT_TRAIN_GT = r"C:\Users\Amma\Desktop\CODE\groundtruth_train.csv"
OUT_TEST_GT  = r"C:\Users\Amma\Desktop\CODE\groundtruth_test.csv"

# ===============================
# LOAD FILES
# ===============================
gt = pd.read_csv(GROUNDTRUTH_PATH)

with open(TRAIN_VIDEOS_PATH) as f:
    train_videos = set(v.strip() for v in f if v.strip())

with open(TEST_VIDEOS_PATH) as f:
    test_videos = set(v.strip() for v in f if v.strip())

# ===============================
# FILTER
# ===============================
gt_train = gt[gt["video_name"].isin(train_videos)]
gt_test  = gt[gt["video_name"].isin(test_videos)]

# ===============================
# SAVE
# ===============================
gt_train.to_csv(OUT_TRAIN_GT, index=False)
gt_test.to_csv(OUT_TEST_GT, index=False)

# ===============================
# REPORT
# ===============================
print("✅ Groundtruth split completed\n")

print(f"Train videos       : {len(train_videos)}")
print(f"Test videos        : {len(test_videos)}")

print(f"Train GT rows      : {len(gt_train)}")
print(f"Test GT rows       : {len(gt_test)}")

print("\nSaved files:")
print(OUT_TRAIN_GT)
print(OUT_TEST_GT)
