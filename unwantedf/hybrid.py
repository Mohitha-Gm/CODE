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
    r"C:\Users\Amma\Desktop\CODE\Inference_Videos\infvid8.mp4"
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
# SUPER SIMPLE PUSHUP LOGIC
# ================================
UP_ANGLE = 160     # fully straight arms
DOWN_ANGLE = 120   # deep pushup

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

    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark

        # average left+right joints
        def avg(a, b):
            return ((a.x + b.x) / 2,
                    (a.y + b.y) / 2,
                    (a.z + b.z) / 2)

        shoulder = avg(lm[11], lm[12])
        elbow    = avg(lm[13], lm[14])
        wrist    = avg(lm[15], lm[16])

        SEW = calculate_angle(shoulder, elbow, wrist)

        # -------- STATE MACHINE (VERY RELIABLE) --------
        if state == "UP" and SEW <= DOWN_ANGLE:
            state = "DOWN"

        elif state == "DOWN" and SEW >= UP_ANGLE:
            state = "UP"
            pushup_count += 1   # count one rep

        # draw skeleton
        mp_draw.draw_landmarks(
            frame,
            res.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    # Display
    cv2.putText(frame, f"Pushups: {pushup_count}",
                (20, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 255, 0), 3)

    cv2.putText(frame, f"State: {state}",
                (350, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 0), 3)

    out.write(frame)
    cv2.imshow("Pushup Counter (Stable)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\nTotal pushups counted: {pushup_count}")
print("Saved video: pushup_output.mp4")
