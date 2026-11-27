# scripts/plot_provided_only.py
#
# 교수님이 제공한 높이 보정만 비교하는 그래프 (raw vs target)
# p1_2_post_processing.py를 먼저 실행해서 data/processed/에 _raw.npy, _target.npy가 있어야 함
#
# 출력: data/processed/plots/{이름}_provided_only.png

import os
from glob import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

LEFT_FOOT, RIGHT_FOOT = 31, 32
L_HIP, R_HIP = 23, 24


def get_fps(base):
    """p1에서 저장한 fps 읽기 (없으면 None)"""
    for path in glob(os.path.join(RAW_KEYPOINTS_DIR, "**", f"{base}.npz"), recursive=True):
        npz = np.load(path, allow_pickle=True)
        if "fps" in npz.files:
            return float(npz["fps"])
    return None


def main():
    raw_paths = sorted(glob(os.path.join(OUT_DIR, "*_raw.npy")))
    if not raw_paths:
        print("data/processed/에 _raw.npy가 없음 → p1_2_post_processing.py 먼저 실행")
        return

    for raw_path in raw_paths:
        base = os.path.basename(raw_path)[:-len("_raw.npy")]
        target_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        if not os.path.exists(target_path):
            continue

        raw = np.load(raw_path)
        target = np.load(target_path)

        fps = get_fps(base)
        t = np.arange(len(raw)) / fps if fps else np.arange(len(raw))
        xlabel = "Time (s)" if fps else "Frame"

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        # (위) 발 높이
        ax = axes[0]
        ax.plot(t, np.minimum(raw[:, LEFT_FOOT, 1], raw[:, RIGHT_FOOT, 1]),
                color="#9aa0a6", lw=2, label="Before (raw)")
        ax.plot(t, np.minimum(target[:, LEFT_FOOT, 1], target[:, RIGHT_FOOT, 1]),
                color="#1a73e8", lw=2, label="After (height correction)")
        ax.axhline(0, color="black", lw=1, ls="--", label="Ground (y=0)")
        ax.set_title("Lowest foot height")
        ax.set_ylabel("y (m)")
        ax.legend(loc="center right")
        ax.grid(alpha=0.3)

        # (아래) 골반 높이
        ax = axes[1]
        ax.plot(t, (raw[:, L_HIP, 1] + raw[:, R_HIP, 1]) / 2,
                color="#9aa0a6", lw=2, label="Before (raw)")
        ax.plot(t, (target[:, L_HIP, 1] + target[:, R_HIP, 1]) / 2,
                color="#1a73e8", lw=2, label="After (height correction)")
        ax.axhline(0, color="black", lw=1, ls="--")
        ax.set_title("Pelvis height")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("y (m)")
        ax.legend(loc="center right")
        ax.grid(alpha=0.3)

        fig.tight_layout()
        out = os.path.join(PLOT_DIR, f"{base}_provided_only.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved → {out}")


if __name__ == "__main__":
    main()