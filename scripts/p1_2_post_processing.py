# scripts/p1_2_post_processing.py
#
# 후처리 3가지 결과를 만들어서 비교함
#   raw    : 후처리 전 (BlazePose 원본)
#   target : 교수님이 제공한 높이 보정만 적용
#   final  : 내 후처리 = ① 스무딩 → ② 제공된 높이 보정 → ③ 점프 높이 복원
#
# 출력 (data/processed/)
#   {이름}_raw / _target / _final  .npy, .csv  (csv는 Unity용)
#   {이름}_metrics.csv                         (수치 비교표)
#   plots/{이름}_*.png                          (비교 그래프)

import os
import sys
from glob import glob

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# viser로 볼 데이터: "raw" / "target" / "final"
VIS_MODE = "final"

# ---------------- 설정값 ----------------
SMOOTH_WINDOW = 9        # 스무딩 창 크기 (홀수). 클수록 부드럽지만 빠른 동작이 뭉개짐
SMOOTH_ORDER = 2         # 창 안에서 맞출 다항식 차수
GROUND_PERCENTILE = 90   # 화면에서 바닥 높이를 정할 때 쓰는 백분위
JUMP_DEADBAND = 0.02     # 이보다 낮은 들림(m)은 잡음으로 보고 0 처리

# BlazePose 관절 번호
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_ANKLE, R_ANKLE = 27, 28
LEFT_FOOT, RIGHT_FOOT = 31, 32
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]   # 발목, 뒤꿈치, 발끝
END_JOINTS = [L_WRIST, R_WRIST, L_ANKLE, R_ANKLE]


# =====================================================================
# 1. 데이터 불러오기
# =====================================================================
def load_raw_keypoints(npz_path):
    """
    return
      raw_seq   : (T, 33, 3)  3D world 좌표 (m, 골반 원점)
      image_seq : (T, 33, 2)  2D 화면 좌표 (0~1) / 없으면 None
      meta      : {"size": (W, H), "fps": fps}
    """
    npz = np.load(npz_path, allow_pickle=True)
    df = pd.DataFrame(npz["data"],
                      columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts_seq.append(group[["x", "y", "z"]].values)
    raw_seq = np.asarray(pts_seq, dtype=np.float64)

    image_seq, meta = None, {"size": None, "fps": None}
    if "image" in npz.files and len(npz["image"]) == len(raw_seq):
        image_seq = npz["image"].astype(np.float64)
        meta["size"] = tuple(int(v) for v in npz["size"])
        meta["fps"] = float(npz["fps"])

    return raw_seq, image_seq, meta


# =====================================================================
# 2. 높이 후처리
# =====================================================================
def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """
    seq = raw_seq.copy()

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


# =====================================================================
# 3. 내 후처리 ①: Savitzky-Golay 스무딩 (떨림 제거)
# =====================================================================
def savgol_smooth(seq, window=SMOOTH_WINDOW, order=SMOOTH_ORDER):
    """
    시간 축(axis 0)으로 Savitzky-Golay 필터 적용.
    각 프레임 주변 window개 프레임에 2차 곡선을 맞추고, 그 곡선의 가운데 값을 사용.
    → 단순 평균보다 빠른 동작의 꼭짓점(팔을 끝까지 올린 순간 등)이 덜 뭉개짐
    """
    seq = np.asarray(seq, dtype=np.float64)
    T = len(seq)

    # 영상이 창보다 짧으면 창 크기를 줄임
    window = min(window, T if T % 2 == 1 else T - 1)
    if window <= order + 1:
        return seq.copy()

    half = window // 2
    x = np.arange(-half, half + 1)
    A = np.vander(x, order + 1, increasing=True)     # [1, x, x^2]
    coeffs = np.linalg.pinv(A)[0]                    # 가운데(x=0) 값을 구하는 가중치

    flat = seq.reshape(T, -1)
    padded = np.pad(flat, ((half, half), (0, 0)), mode="edge")
    windows = sliding_window_view(padded, window, axis=0)   # (T, D, window)
    smoothed = windows @ coeffs

    return smoothed.reshape(seq.shape)


# =====================================================================
# 4. 내 후처리 ③: 화면 좌표로 점프 높이 복원
# =====================================================================
def estimate_jump_height(raw_seq, image_seq, size):
    """
    3D world 좌표는 골반이 항상 원점 → 몸 전체가 위로 뜨는 정보가 없음.
    2D 화면 좌표에는 사람이 화면에서 위로 올라가는 움직임이 남아 있음.

    1) 발의 화면 위치(픽셀)를 구하고, 서 있을 때의 발 위치 = 바닥선으로 정함
    2) 바닥선보다 얼마나 위에 있는지(픽셀)를 계산
    3) 몸통 길이(m) / 몸통 길이(픽셀)로 '1픽셀 = 몇 m'를 구해서 미터로 변환
    """
    W, H = size
    px = image_seq.copy()
    px[..., 0] *= W
    px[..., 1] *= H
    px = savgol_smooth(px)    # 화면 좌표도 떨림 제거

    # (a) 픽셀 → 미터 환산 비율 (몸통 길이 기준)
    shoulder_3d = (raw_seq[:, L_SHOULDER] + raw_seq[:, R_SHOULDER]) / 2
    hip_3d = (raw_seq[:, L_HIP] + raw_seq[:, R_HIP]) / 2
    torso_m = np.linalg.norm(shoulder_3d - hip_3d, axis=1)

    shoulder_2d = (px[:, L_SHOULDER] + px[:, R_SHOULDER]) / 2
    hip_2d = (px[:, L_HIP] + px[:, R_HIP]) / 2
    torso_px = np.linalg.norm(shoulder_2d - hip_2d, axis=1)

    valid = torso_px > 1
    m_per_px = float(np.median(torso_m[valid] / torso_px[valid]))

    # (b) 바닥선: 화면에서 가장 아래 있는 발 관절 (y는 아래쪽이 +)
    foot_px = px[:, FOOT_JOINTS, 1].max(axis=1)
    ground_px = float(np.percentile(foot_px, GROUND_PERCENTILE))

    # (c) 바닥에서 떨어진 높이 (m)
    lift = (ground_px - foot_px) * m_per_px
    lift[lift < JUMP_DEADBAND] = 0.0          # 작은 흔들림은 잡음으로 처리
    lift = np.clip(savgol_smooth(lift), 0, None)

    info = {"m_per_px": m_per_px, "ground_px": ground_px}
    return lift, info


def create_final(raw_seq, image_seq, meta):
    """내 후처리: ① 스무딩 → ② 제공된 높이 보정 → ③ 점프 높이 복원"""
    smooth_seq = savgol_smooth(raw_seq)                      # ①
    final_seq = create_height_corrected_target(smooth_seq)   # ②

    lift = np.zeros(len(raw_seq))
    info = None
    if image_seq is not None:                                # ③
        lift, info = estimate_jump_height(raw_seq, image_seq, meta["size"])
        final_seq[:, :, 1] += lift[:, None]
    else:
        print("  ⚠ 2D 화면 좌표가 없음 → 점프 복원 생략 (수정된 p1로 다시 추출하세요)")

    return final_seq, smooth_seq, lift, info


# =====================================================================
# 5. 수치 비교
# =====================================================================
def lowest_foot_y(seq):
    return np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])


def pelvis_y(seq):
    return (seq[:, L_HIP, 1] + seq[:, R_HIP, 1]) / 2


def jitter(seq, joints=None):
    """떨림 = 가속도 크기 평균 (mm/frame²). 위치가 매끄러우면 작음"""
    s = seq if joints is None else seq[:, joints]
    acc = s[2:] - 2 * s[1:-1] + s[:-2]
    return float(np.linalg.norm(acc, axis=-1).mean() * 1000)


def compute_metrics(name, seq):
    foot = lowest_foot_y(seq)
    pel = pelvis_y(seq)
    return {
        "version": name,
        "바닥 뚫림 프레임(%)": round(float((foot < -0.01).mean() * 100), 1),
        "공중 프레임(%)": round(float((foot > 0.03).mean() * 100), 1),
        "최대 발 높이(m)": round(float(foot.max()), 3),
        "골반 높이 변화폭(m)": round(float(pel.max() - pel.min()), 3),
        "전체 떨림(mm/f²)": round(jitter(seq), 2),
        "손목·발목 떨림(mm/f²)": round(jitter(seq, END_JOINTS), 2),
    }


# =====================================================================
# 6. 비교 그래프
# =====================================================================
def save_plots(base, raw_seq, target_seq, final_seq, smooth_seq, lift, fps):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ⚠ matplotlib 없음 → 그래프 생략 (pip install matplotlib)")
        return

    T = len(raw_seq)
    t = np.arange(T) / fps if fps else np.arange(T)
    xlabel = "Time (s)" if fps else "Frame"
    colors = {"raw": "#9aa0a6", "target": "#1a73e8", "final": "#e8710a"}

    # (1) 발 높이: 바닥 뚫림 + 점프
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, lowest_foot_y(raw_seq), color=colors["raw"], label="Raw")
    ax.plot(t, lowest_foot_y(target_seq), color=colors["target"], label="Provided (height correction)")
    ax.plot(t, lowest_foot_y(final_seq), color=colors["final"], label="Mine (smooth + jump)")
    ax.axhline(0, color="black", lw=1, ls="--", label="Ground (y=0)")
    ax.set_title("Lowest foot height")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("y (m)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"{base}_1_foot_height.png"), dpi=150)
    plt.close(fig)

    # (2) 골반 높이: 몸 전체가 위로 뜨는지
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, pelvis_y(raw_seq), color=colors["raw"], label="Raw")
    ax.plot(t, pelvis_y(target_seq), color=colors["target"], label="Provided")
    ax.plot(t, pelvis_y(final_seq), color=colors["final"], label="Mine")
    ax.set_title("Pelvis height (whole-body vertical motion)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("y (m)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"{base}_2_pelvis_height.png"), dpi=150)
    plt.close(fig)

    # (3) 떨림: 손목 위치 raw vs 스무딩 (앞부분 확대)
    n = min(T, int(fps * 5) if fps else 150)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t[:n], raw_seq[:n, R_WRIST, 0], color=colors["raw"], lw=1.5, label="Raw")
    ax.plot(t[:n], smooth_seq[:n, R_WRIST, 0], color=colors["final"], lw=2, label="Smoothed")
    ax.set_title("Right wrist x position (jitter)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("x (m)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"{base}_3_wrist_jitter.png"), dpi=150)
    plt.close(fig)

    # (4) 복원된 점프 높이
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(t, lift, color=colors["final"], alpha=0.4)
    ax.plot(t, lift, color=colors["final"])
    ax.set_title("Recovered jump height (from 2D image)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("height (m)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"{base}_4_jump_height.png"), dpi=150)
    plt.close(fig)

    print(f"  Plots saved → {PLOT_DIR}")


# =====================================================================
# 7. Unity CSV 저장 (교수님 코드)
# =====================================================================
def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """
    T, n_landmarks, _ = motion.shape

    rows = []
    for t in range(T):
        for landmark in range(n_landmarks):
            x, y, z = motion[t, landmark]
            rows.append([t, landmark, float(x), float(y), float(z), 1.0])

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"  Unity CSV saved: {output_path}  ({T} frames)")


# =====================================================================
# main
# =====================================================================
def main():
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "**", "*.npz"), recursive=True))
    print(f"Found {len(paths)} raw keypoint files")
    if not paths:
        return

    last = None
    for path in paths:
        base = os.path.basename(path).replace(".npz", "")
        print(f"\n===== {base} =====")

        raw_seq, image_seq, meta = load_raw_keypoints(path)
        print(f"  Frames: {len(raw_seq)}")

        target_seq = create_height_corrected_target(raw_seq)
        final_seq, smooth_seq, lift, info = create_final(raw_seq, image_seq, meta)
        if info:
            print(f"  1 px = {info['m_per_px'] * 100:.3f} cm, "
                  f"바닥선 = {info['ground_px']:.1f} px, "
                  f"최대 점프 = {lift.max():.3f} m")

        for tag, seq in [("raw", raw_seq), ("target", target_seq), ("final", final_seq)]:
            np.save(os.path.join(OUT_DIR, f"{base}_{tag}.npy"), seq)
            export_unity_csv(seq, os.path.join(OUT_DIR, f"{base}_{tag}.csv"))

        metrics = pd.DataFrame([
            compute_metrics("raw", raw_seq),
            compute_metrics("target (provided)", target_seq),
            compute_metrics("final (mine)", final_seq),
        ])
        metrics.to_csv(os.path.join(OUT_DIR, f"{base}_metrics.csv"),
                       index=False, encoding="utf-8-sig")
        print("\n" + metrics.to_string(index=False))

        save_plots(base, raw_seq, target_seq, final_seq, smooth_seq, lift, meta["fps"])
        last = (base, meta["fps"])

    print("\nDone processing all keypoint files.")

    # 시각화 (마지막 파일)
    base, fps = last
    motion = np.load(os.path.join(OUT_DIR, f"{base}_{VIS_MODE}.npy"))
    print(f"Visualizing [{VIS_MODE}] {base}: {motion.shape}")
    vis = PoseViser(fps=int(round(fps)) if fps else 30)
    vis.play_sequence(motion)


if __name__ == "__main__":
    main()