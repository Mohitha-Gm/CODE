import cv2
import mediapipe as mp
import numpy as np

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

# ================================
# Pose setup
# ================================
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ================================
# Video IO
# ================================
cap = cv2.VideoCapture(
    r"C:\Users\Amma\Desktop\CODE\Dataset_Curated\test\push-up_20.mp4"
)

w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter(
    "pushup_front_output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

# ================================
# FRONT-VIEW PUSHUP LOGIC (FIXED)
# ================================

UP_DROP = 0.02      # elbows almost level with shoulders
DOWN_DROP = 0.08    # elbows clearly lower than shoulders

MAX_ELBOW_WIDTH = 0.35   # too wide = bad pushup
MIN_DROP_FOR_VALID = 0.06  # must go deep enough

state = "UP"
pushup_count = 0
last_rep_quality = "GOOD"

# ================================
# Main Loop
# ================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark

        def avg(a, b):
            return ((a.x + b.x) / 2,
                    (a.y + b.y) / 2,
                    (a.z + b.z) / 2)

        left_elbow  = (lm[13].x, lm[13].y)
        right_elbow = (lm[14].x, lm[14].y)

        shoulder = avg(lm[11], lm[12])
        elbow    = avg(lm[13], lm[14])
        wrist    = avg(lm[15], lm[16])

        # ===== FRONT-VIEW METRICS =====
        elbow_drop = elbow[1] - shoulder[1]      # vertical drop
        elbow_width = abs(left_elbow[0] - right_elbow[0])  # side spread

        # -------- CORRECTED STATE MACHINE --------
        if state == "UP" and elbow_drop >= DOWN_DROP:
            state = "DOWN"

        elif state == "DOWN" and elbow_drop <= UP_DROP:
            state = "UP"
            pushup_count += 1

            # ---- QUALITY CHECK FOR THIS REP ----
            if (elbow_width > MAX_ELBOW_WIDTH) or (elbow_drop < MIN_DROP_FOR_VALID):
                last_rep_quality = "BAD"
            else:
                last_rep_quality = "GOOD"

        # draw skeleton
        mp_draw.draw_landmarks(
            frame,
            res.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        # show elbow metrics (debug)
        cv2.putText(
            frame,
            f"drop: {elbow_drop:.3f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 255),
            2,
        )

        cv2.putText(
            frame,
            f"width: {elbow_width:.3f}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 255),
            2,
        )

    # ===== OVERLAY ON VIDEO =====
    cv2.putText(frame, f"Pushups: {pushup_count}",
                (20, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1, (0, 255, 0), 3)

    cv2.putText(frame, f"State: {state}",
                (350, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 0), 3)

    cv2.putText(frame, f"Last rep: {last_rep_quality}",
                (20, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255) if last_rep_quality=="BAD" else (0,255,0), 3)

    out.write(frame)
    cv2.imshow("Front Pushup Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\nTotal pushups counted: {pushup_count}")
print("Saved video: pushup_front_output.mp4")
