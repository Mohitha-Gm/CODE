import os, cv2, glob
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

BASE = "Dataset_Curated"

# ---------- Helper to save explanations ----------
def save_explanation(filename, title, bullets):
    with open(filename, "w") as f:
        f.write(title + "\n")
        f.write("=" * len(title) + "\n\n")
        for b in bullets:
            f.write("- " + b + "\n")

# =================================================
# 1) VIDEO EDA (TRAIN + TEST)
# =================================================

def video_stats(folder):
    rows = []
    for f in os.listdir(folder):
        if f.endswith(".mp4"):
            path = os.path.join(folder, f)
            cap = cv2.VideoCapture(path)

            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frames / max(fps, 1)

            rows.append({
                "video": f,
                "fps": round(fps,2),
                "frames": frames,
                "width": w,
                "height": h,
                "duration_sec": round(duration,2)
            })

    return pd.DataFrame(rows)

print("\n=== VIDEO EDA ===")

train_df = video_stats(os.path.join(BASE, "train"))
test_df  = video_stats(os.path.join(BASE, "test"))

train_df.to_csv("eda_train_videos.csv", index=False)
test_df.to_csv("eda_test_videos.csv", index=False)

save_explanation(
    "eda_train_videos_README.txt",
    "Train Video EDA Explanation",
    [
        "Basic properties of training videos.",
        "FPS checks frame-rate consistency.",
        "Frames tells video length.",
        "Width/Height checks resolution consistency.",
        "Duration flags very short/long clips."
    ]
)

save_explanation(
    "eda_test_videos_README.txt",
    "Test Video EDA Explanation",
    [
        "Same metrics as training but for test set.",
        "Used to check train–test mismatch.",
        "If very different, model may generalize poorly."
    ]
)

# =================================================
# 2) GROUND TRUTH MERGED EDA
# =================================================

print("\n=== GROUND TRUTH EDA ===")

gt_files = glob.glob("groundtruth*.csv") + \
           glob.glob(os.path.join(BASE, "test", "groundtruth_test.csv"))

if len(gt_files) == 0:
    raise FileNotFoundError("No groundtruth CSV found!")

all_rows = []
for f in gt_files:
    df = pd.read_csv(f)
    df["source_file"] = f
    all_rows.append(df)

gt_all = pd.concat(all_rows, ignore_index=True)

gt_all.to_csv("eda_all_groundtruth_merged.csv", index=False)
gt_all.describe(include="all").to_csv("eda_groundtruth_summary.csv")

save_explanation(
    "eda_groundtruth_README.txt",
    "Ground Truth EDA Explanation",
    [
        "Merges all ground-truth CSV files.",
        "Helps find missing values and inconsistencies.",
        "Used to study label distribution.",
        "Useful for debugging annotations."
    ]
)

# =================================================
# 3) CLASS BALANCE (ROBUST)
# =================================================

print("\n=== CLASS BALANCE ===")

possible_cols = [c for c in gt_all.columns if 
                 any(k in c.lower() for k in 
                     ["label","class","verdict","quality","status","result"])]

if len(possible_cols) == 0:
    print("⚠️ No obvious label column found!")
    print("Available columns:", list(gt_all.columns))

    pd.Series(list(gt_all.columns)).to_csv("eda_column_list.csv", index=False)

    save_explanation(
        "eda_column_list_README.txt",
        "Column List Explanation",
        [
            "Your dataset does not contain a clear 'label' column.",
            "Open eda_column_list.csv and tell me which column is GOOD/BAD.",
            "I will update the script exactly for you."
        ]
    )
else:
    label_col = possible_cols[0]
    class_counts = gt_all[label_col].value_counts()
    class_counts.to_csv("eda_class_counts.csv")

    save_explanation(
        "eda_class_counts_README.txt",
        "Class Balance Explanation",
        [
            f"Uses column: {label_col} as target label.",
            "Shows whether dataset is balanced.",
            "If one class dominates, use class weighting or augmentation."
        ]
    )

    print(f"Class counts saved using column: {label_col}")

# =================================================
# 4) COVERAGE CHECK (TEST)
# =================================================

print("\n=== COVERAGE CHECK (TEST) ===")

test_videos = {f for f in os.listdir(os.path.join(BASE,"test")) 
               if f.endswith(".mp4")}

gt_test = pd.read_csv(os.path.join(BASE,"test","groundtruth_test.csv"))

video_cols = [c for c in gt_test.columns if "video" in c.lower()]

if len(video_cols) == 0:
    print("⚠️ No 'video' column found in groundtruth_test.csv")
    print("Columns:", list(gt_test.columns))
    video_col = gt_test.columns[0]
else:
    video_col = video_cols[0]

gt_videos = set(gt_test[video_col].dropna().unique())

missing = test_videos - gt_videos
extra   = gt_videos - test_videos

pd.Series(list(missing)).to_csv("missing_labels.csv", index=False)

save_explanation(
    "missing_labels_README.txt",
    "Missing Labels Explanation",
    [
        "Videos that exist but have no ground-truth rows.",
        "Either remove them or annotate them.",
        "Do NOT evaluate model on these."
    ]
)

print("Saved missing_labels.csv")

# =================================================
# 5) MODEL PERFORMANCE EDA (OPTIONAL)
# =================================================

if os.path.exists("test_predictions.csv"):
    print("\n=== MODEL PERFORMANCE EDA ===")

    df_pred = pd.read_csv("test_predictions.csv")

    if {"gt","pred"}.issubset(df_pred.columns):

        report = classification_report(df_pred["gt"], df_pred["pred"])
        with open("eda_classification_report.txt","w") as f:
            f.write(report)

        cm = confusion_matrix(df_pred["gt"], df_pred["pred"])
        pd.DataFrame(cm).to_csv("eda_confusion_matrix.csv", index=False)

        hard = df_pred[df_pred["gt"] != df_pred["pred"]]
        hard.to_csv("hard_samples.csv", index=False)

        save_explanation(
            "eda_model_README.txt",
            "Model EDA Explanation",
            [
                "classification_report → precision, recall, F1.",
                "confusion_matrix → which classes are confused.",
                "hard_samples.csv → failures to inspect manually."
            ]
        )
    else:
        print("⚠️ test_predictions.csv must contain columns: gt, pred")

else:
    print("\nNo test_predictions.csv found — skipping model EDA.")

print("\n====== EDA COMPLETE ======")
