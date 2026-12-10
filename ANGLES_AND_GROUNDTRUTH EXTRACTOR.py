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
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# ================================
# Video IO
# ================================
cap = cv2.VideoCapture(r"C:\Users\Amma\Desktop\pushup-count\push-up\push-up_1.mp4")
w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter(
    "pushup_output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

# ================================
# Parameters (UNCHANGED)
# ================================
FRAME_WINDOW = 24
EW_REF = 100
EW_THRESH = 20
ANGLE_VAR_THRESH = 5

C1_MIN = 140
C1_MAX = 200

sew_hist = deque(maxlen=FRAME_WINDOW)
ew_hist = deque(maxlen=FRAME_WINDOW)

# ================================
# COUNTING LOGIC (FROM 2ND CODE)
# ================================
UP_THRESHOLD = 155
DOWN_THRESHOLD = 138

state = "UP"
pushup_count = 0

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
    warnings = []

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

        # ================================
        # C1: Dynamic body alignment
        # ================================
        c1_ok = C1_MIN <= SHA <= C1_MAX
        if not c1_ok:
            form = "BAD"
            warnings.append("C1 FAIL")

        # ================================
        # Temporal rules (UNCHANGED)
        # ================================
        if len(sew_hist) == FRAME_WINDOW:
            mean_EW = np.mean(ew_hist)
            diff = (abs(sew_hist[0]-sew_hist[11]) +
                    abs(sew_hist[11]-sew_hist[23])) / 2

            c4_ok = abs(mean_EW - EW_REF) >= EW_THRESH
            c6_ok = diff > ANGLE_VAR_THRESH

            if not c4_ok:
                warnings.append("C4 FAIL")
            if not c6_ok:
                warnings.append("C6 FAIL")

        # ================================
        # PUSHUP COUNTING (COPIED LOGIC)
        # ================================
        if state == "UP" and SEW <= DOWN_THRESHOLD:
            state = "DOWN"
        elif state == "DOWN" and SEW >= UP_THRESHOLD:
            state = "UP"
            pushup_count += 1

        mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # ================================
        # RULE TEXT (STATIC)
        # ================================
        y = 30
        rules = [
            "RULE C1: 140° ≤ SHA ≤ 200°",
            "RULE C4: EW far from 100°",
            "RULE C6: Angle variance > 5° (24f)"
        ]
        for r in rules:
            cv2.putText(frame, r, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            y += 24

        # ================================
        # LIVE VALUES
        # ================================
        y += 10
        live = [
            f"SHA: {SHA:.1f}",
            f"SEW: {SEW:.1f}",
            f"EW: {EW:.1f}"
        ]
        for l in live:
            cv2.putText(frame, l, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            y += 22

        # ================================
        # STATUS
        # ================================
        cv2.putText(frame, f"Pushups: {pushup_count}",
                    (20, h-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

        cv2.putText(frame, f"State: {state}",
                    (350, h-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (255,255,0), 3)

        cv2.putText(frame, f"Form: {form}",
                    (550, h-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,255,0) if form=="GOOD" else (0,0,255), 3)

        for i, wtxt in enumerate(warnings[:2]):
            cv2.putText(frame, wtxt, (20, y + 20*i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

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

print("================================")
print("DONE")
print("Saved video: pushup_output.mp4")
print(f"Total pushups: {pushup_count}")
print("================================")
