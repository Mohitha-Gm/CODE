import cv2
import mediapipe as mp
import numpy as np
import torch
import os
import pandas as pd
from tqdm import tqdm

# ================================
# GPU SETUP
# ================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ================================
# DATASET PATH
# ================================
INPUT_FOLDER = r"C:\Users\Amma\Desktop\CODE\train_good"

STUDY_FOLDER = r"C:\Users\Amma\Desktop\CODE\machine_study"
os.makedirs(STUDY_FOLDER, exist_ok=True)

# ================================
# BACS PARAMETERS
# ================================
FRAME_WINDOW = 24

ideal_pose = torch.tensor([160.0,90.0,100.0],device=device)
std_pose = torch.tensor([15.0,20.0,25.0],device=device)
weights = torch.tensor([0.4,0.4,0.2],device=device)

def compute_bacs(rep_np):

    rep = torch.tensor(rep_np,dtype=torch.float32,device=device)

    std = torch.maximum(std_pose,torch.tensor(1e-6,device=device))
    dev = torch.abs(rep-ideal_pose)/(2*std)

    score = 1.0 - torch.clamp(torch.mean(torch.sum(weights*dev,dim=1)),0,1)

    return float(score.cpu())


def resample_rep(rep,target_len=24):

    idx = np.linspace(0,len(rep)-1,target_len)
    idx = np.round(idx).astype(int)

    return rep[idx]


# ================================
# HELPER FUNCTIONS
# ================================
def calculate_angle(a,b,c):

    a,b,c = np.array(a),np.array(b),np.array(c)

    ba = a-b
    bc = c-b

    if np.linalg.norm(ba)==0 or np.linalg.norm(bc)==0:
        return 0

    cosang = np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc))

    return np.degrees(np.arccos(np.clip(cosang,-1,1)))


def angle_from_horizontal(p1,p2):

    dx = p2[0]-p1[0]
    dy = p2[1]-p1[1]

    return abs(np.degrees(np.arctan2(dy,dx)))


def signed_point_line_distance(point,line_start,line_end):

    point=np.array(point[:2])
    line_start=np.array(line_start[:2])
    line_end=np.array(line_end[:2])

    line_vec=line_end-line_start
    point_vec=point-line_start

    if np.linalg.norm(line_vec)==0:
        return 0

    cross=np.cross(line_vec,point_vec)

    return cross/np.linalg.norm(line_vec)


# ================================
# POSE MODEL
# ================================
mp_pose = mp.solutions.pose

# ================================
# VIDEO LIST
# ================================
video_files=[f for f in os.listdir(INPUT_FOLDER) if f.endswith(".mp4")]

# ================================
# ALGORITHM CONFIGS
# ================================
algorithms={

"tweak_train_good":
{
"hip_high":-0.05,
"hip_low":0.09,
"lumbar":150,
"neck":130,
"viol_ratio":0.25,
"bacs_override":False
},

"thisworksfine":
{
"hip_high":-0.05,
"hip_low":0.09,
"lumbar":140,
"neck":120,
"viol_ratio":0.35,
"bacs_override":False
},

"march2":
{
"hip_high":-0.08,
"hip_low":0.13,
"lumbar":145,
"neck":120,
"viol_ratio":0.40,
"bacs_override":True
},

"march4":
{
"hip_high":-0.08,
"hip_low":0.13,
"lumbar":145,
"neck":120,
"viol_ratio":0.40,
"bacs_override":True
}

}

# ================================
# RUN ALGORITHMS
# ================================
all_results=[]

for algo_name,config in algorithms.items():

    print("\nRunning:",algo_name)

    pose=mp_pose.Pose()

    for video in tqdm(video_files):

        cap=cv2.VideoCapture(os.path.join(INPUT_FOLDER,video))

        state="UP"

        rep_buffer=[]
        rep_no=0

        violation_count=0
        frame_count=0

        while True:

            ret,frame=cap.read()
            if not ret:
                break

            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

            res=pose.process(rgb)

            if not res.pose_landmarks:
                continue

            lm=res.pose_landmarks.landmark

            def avg(a,b):

                return ((a.x+b.x)/2,(a.y+b.y)/2,(a.z+b.z)/2)

            shoulder=avg(lm[11],lm[12])
            elbow=avg(lm[13],lm[14])
            wrist=avg(lm[15],lm[16])
            hip=avg(lm[23],lm[24])
            ankle=avg(lm[27],lm[28])
            ear=avg(lm[7],lm[8])
            knee=avg(lm[25],lm[26])

            SHA=calculate_angle(shoulder,hip,ankle)
            SEW=calculate_angle(shoulder,elbow,wrist)
            EW=angle_from_horizontal(elbow,wrist)

            if state=="DOWN":

                rep_buffer.append([SHA,SEW,EW])

                frame_count+=1

                hip_dev=signed_point_line_distance(hip,shoulder,ankle)

                lumbar_angle=calculate_angle(shoulder,hip,knee)
                neck_angle=calculate_angle(ear,shoulder,hip)

                posture_bad=False

                if hip_dev<config["hip_high"] or hip_dev>config["hip_low"]:
                    posture_bad=True

                if lumbar_angle<config["lumbar"]:
                    posture_bad=True

                if neck_angle<config["neck"]:
                    posture_bad=True

                if posture_bad:
                    violation_count+=1

            if state=="UP" and SEW<=138:

                state="DOWN"
                rep_buffer=[]
                violation_count=0
                frame_count=0

            elif state=="DOWN" and SEW>=155:

                state="UP"
                rep_no+=1

                viol_ratio=violation_count/max(frame_count,1)

                rep_form_ok = viol_ratio <= config["viol_ratio"]

                if len(rep_buffer)>=5:

                    rep_arr=resample_rep(np.array(rep_buffer),FRAME_WINDOW)
                    bacs=compute_bacs(rep_arr)

                else:
                    bacs=0

                if config["bacs_override"]:

                    if bacs>=0.65:
                        rep_form_ok=True
                    elif bacs<0.45:
                        rep_form_ok=False

                verdict="GOOD" if rep_form_ok else "BAD"

                all_results.append({

                "algorithm":algo_name,
                "video":video,
                "rep":rep_no,
                "verdict":verdict,
                "bacs":bacs

                })

        cap.release()


# ================================
# SAVE RAW RESULTS
# ================================
df=pd.DataFrame(all_results)

for algo in algorithms:

    df[df.algorithm==algo].to_csv(

    os.path.join(STUDY_FOLDER,f"{algo}_results.csv"),
    index=False)

# ================================
# PERFORMANCE EVALUATION
# Ground truth = GOOD
# ================================
summary=[]

for algo in algorithms:

    data=df[df.algorithm==algo]

    total=len(data)

    good_pred=(data.verdict=="GOOD").sum()
    bad_pred=(data.verdict=="BAD").sum()

    accuracy=good_pred/total

    mean_bacs=data.bacs.mean()

    summary.append({

    "algorithm":algo,
    "total_reps":total,
    "pred_good":good_pred,
    "pred_bad":bad_pred,
    "accuracy_vs_ground_truth":accuracy,
    "mean_bacs":mean_bacs

    })

summary_df=pd.DataFrame(summary)

summary_df.to_csv(

os.path.join(STUDY_FOLDER,"algorithm_summary.csv"),
index=False)

# ================================
# ALGORITHM COMPARISON TABLE
# ================================
comparison=df.pivot_table(

index=["video","rep"],
columns="algorithm",
values="verdict",
aggfunc="first"

)

comparison.to_csv(

os.path.join(STUDY_FOLDER,"algorithm_comparison.csv"))

print("\n==============================")
print("MACHINE STUDY COMPLETE")
print("Results stored in:",STUDY_FOLDER)
print("==============================")