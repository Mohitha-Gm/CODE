import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# ================================
# Helpers
# ================================
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    if np.linalg.norm(ba) == 0 or np.linalg.norm(bc) == 0:
        return 0
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))

def angle_from_horizontal(p1, p2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    return abs(np.degrees(np.arctan2(dy, dx)))

# ================================
# Pose setup
# ================================
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

# ================================
# Video IO
# ================================
cap = cv2.VideoCapture(
    r"C:\Users\Amma\Desktop\CODE\Inference_Videos\diamondpushup4.mp4"
)

w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter(
    "pushup_output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

# ================================
# Parameters
# ================================
FRAME_WINDOW = 24

EW_REF = 100
EW_THRESH = 20

# C1 – Body alignment
C1_MIN = 140
C1_MAX = 200

# ✅ FINAL TORSO RULE (RELAXED & REP-LEVEL)
C7_MIN_SHA = 150
C7_MAX_SHA = 180
C7_BAD_RATIO = 0.65   # must be bad for 65% of rep

# Movement sanity
MIN_SEW_VARIANCE = 2.0

sew_hist = deque(maxlen=FRAME_WINDOW)
ew_hist  = deque(maxlen=FRAME_WINDOW)

# ================================
# Counting logic
# ================================
UP_THRESHOLD = 155
DOWN_THRESHOLD = 138

state = "UP"
pushup_count = 0
rep_form_ok = True

rep_results = []
rep_sha_vals = []
rep_sew_vals = []
rep_ew_vals  = []

frame_idx = 0

# ================================
# Main Loop
# ================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    form = "GOOD"

    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark

        def avg(a, b):
            return ((a.x+b.x)/2, (a.y+b.y)/2, (a.z+b.z)/2)

        shoulder = avg(lm[11], lm[12])
        elbow    = avg(lm[13], lm[14])
        wrist    = avg(lm[15], lm[16])
        hip      = avg(lm[23], lm[24])
        ankle    = avg(lm[27], lm[28])

        SHA = calculate_angle(shoulder, hip, ankle)
        SEW = calculate_angle(shoulder, elbow, wrist)
        EW  = angle_from_horizontal(elbow, wrist)

        sew_hist.append(SEW)
        ew_hist.append(EW)

        # Collect per-rep values
        rep_sha_vals.append(SHA)
        rep_sew_vals.append(SEW)
        rep_ew_vals.append(EW)

        # ================================
        # C1 – Hard body alignment
        # ================================
        if not (C1_MIN <= SHA <= C1_MAX):
            form = "BAD"

        # ================================
        # C4 – Elbow flaring (FIXED LOGIC)
        # ================================
        if len(ew_hist) == FRAME_WINDOW:
            mean_EW = np.mean(ew_hist)
            if abs(mean_EW - EW_REF) > EW_THRESH:
                form = "BAD"

        # ================================
        # C6 – Movement sanity (RELAXED)
        # ================================
        if len(sew_hist) == FRAME_WINDOW:
            diff = (abs(sew_hist[0] - sew_hist[-1]))
            if diff < MIN_SEW_VARIANCE:
                form = "BAD"

        # ================================
        # Rep invalidation
        # ================================
        if form == "BAD":
            rep_form_ok = False

        # ================================
        # State machine
        # ================================
        if state == "UP" and SEW <= DOWN_THRESHOLD:
            state = "DOWN"
            rep_form_ok = True
            rep_sha_vals = []
            rep_sew_vals = []
            rep_ew_vals  = []

        elif state == "DOWN" and SEW >= UP_THRESHOLD:
            state = "UP"

            # ================================
            # ✅ FINAL TORSO CHECK (REP-LEVEL)
            # ================================
            sha_arr = np.array(rep_sha_vals)
            bad_ratio = np.mean(
                (sha_arr < C7_MIN_SHA) |
                (sha_arr > C7_MAX_SHA)
            )

            if bad_ratio > C7_BAD_RATIO:
                rep_form_ok = False

            # ================================
            # Log rep
            # ================================
            pushup_count += int(rep_form_ok)
            rep_results.append(rep_form_ok)

            print(
                f"Rep {pushup_count} | "
                f"SHA(mean/min/max): {sha_arr.mean():.1f} / {sha_arr.min():.1f} / {sha_arr.max():.1f} | "
                f"SEW(mean): {np.mean(rep_sew_vals):.1f} | "
                f"EW(mean): {np.mean(rep_ew_vals):.1f} | "
                f"Verdict: {'GOOD' if rep_form_ok else 'BAD'}"
            )

        mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.putText(frame, f"Pushups: {pushup_count}",
                    (20, h-30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0,255,0), 3)

        cv2.putText(frame, f"State: {state}",
                    (350, h-30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255,255,0), 3)

    frame_idx += 1
    out.write(frame)
    cv2.imshow("Pushup Validator", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================================
# Cleanup
# ================================
cap.release()
out.release()
cv2.destroyAllWindows()

print("\n====================")
print(f"Total pushups counted: {pushup_count}")
print("Saved video: pushup_output.mp4")
