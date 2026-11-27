# scripts/p1_create_raw_keypoints.py
#
# [수정 사항]
# 1. 3D world 좌표와 함께 2D 화면 좌표(pose_landmarks)도 저장
#    → p1_2에서 점프 높이를 복원할 때 사용
# 2. 영상 해상도(width, height)와 fps도 함께 저장
# 3. 이미 받은 영상은 다시 다운로드하지 않음
#
# 기존 "data" 키는 그대로라서 p2_create_dataset.py, p4_predict.py는 수정 없이 동작함

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"

    # [수정] 이미 받은 영상이면 다시 받지 않음
    if os.path.exists(filepath):
        print(f"🎬 Already downloaded → {filepath}")
        return filepath, name

    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))     # [추가] 영상 가로 크기
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))   # [추가] 영상 세로 크기
    fps = cap.get(cv2.CAP_PROP_FPS)                    # [추가] 초당 프레임 수

    pose_rows = []
    image_rows = []   # [추가] 2D 화면 좌표 (프레임 수, 33, 2)
    frame_ids = []    # [추가] 사람이 인식된 프레임 번호

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        # [수정] 3D 좌표와 2D 좌표가 둘 다 있을 때만 저장 (프레임 순서 맞추기)
        if res.pose_world_landmarks and res.pose_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

            # [추가] 화면 좌표: x, y 모두 0~1 (y는 아래쪽이 +)
            image_rows.append(
                [[lm.x, lm.y] for lm in res.pose_landmarks.landmark]
            )
            frame_ids.append(frame_idx)

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    out_path = f"{dir_path}/{name}.npz"
    np.savez(
        out_path,
        data=df.to_numpy(),                                  # 기존과 동일
        image=np.asarray(image_rows, dtype=np.float32),      # [추가]
        frames=np.asarray(frame_ids, dtype=np.int64),        # [추가]
        size=np.asarray([width, height], dtype=np.int64),    # [추가]
        fps=np.asarray(fps, dtype=np.float64),               # [추가]
    )
    print(f"📌 Saved 3D keypoints → {out_path}")
    print(f"   Frames: {len(frame_ids)} / {frame_idx} detected, "
          f"{width}x{height}, {fps:.1f} fps")


def main():
    url_list = ["https://youtube.com/shorts/bT2iY8IjEU0"]
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data


if __name__ == "__main__":
    main()