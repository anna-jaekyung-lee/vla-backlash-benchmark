"""
Success vs relative_displacement (state variable) 그래프.
backlash_rad(intervention parameter) 대신 실제 정책이 겪은 transmission state를 x축으로.
"""
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(csv_path, label, out_path):
    df = pd.read_csv(csv_path)
    df["success"] = (df["n_steps"] < 720).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (a) 기존 방식: backlash_rad 대비 success (에피소드별 jitter로 흩뿌려서 표시)
    ax = axes[0]
    jitter = np.random.uniform(-0.002, 0.002, size=len(df))
    ax.scatter(df["backlash_rad"] + jitter, df["success"], alpha=0.4, s=20)
    grp = df.groupby("backlash_rad")["success"].mean()
    ax.plot(grp.index, grp.values, "ro-", label="mean success rate")
    ax.set_xlabel("backlash_rad (intervention parameter)")
    ax.set_ylabel("success (0/1)")
    ax.set_title(f"{label}: success vs backlash_rad\n(injected parameter)")
    ax.legend()

    # (b) 새 방식: 실제 relative_displacement 대비 success
    ax = axes[1]
    ax.scatter(df["mean_abs_relative_displacement"], df["success"], alpha=0.4, s=20, c="green")
    # 구간별 이동평균으로 추세선
    df_sorted = df.sort_values("mean_abs_relative_displacement")
    bins = pd.cut(df_sorted["mean_abs_relative_displacement"], bins=10)
    grp2 = df_sorted.groupby(bins, observed=True)["success"].mean()
    bin_centers = [interval.mid for interval in grp2.index]
    ax.plot(bin_centers, grp2.values, "b^-", label="binned mean success rate")
    ax.set_xlabel("mean_abs_relative_displacement (observed state variable)")
    ax.set_ylabel("success (0/1)")
    ax.set_title(f"{label}: success vs relative_displacement\n(observed transmission state)")
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"저장됨: {out_path}")


if __name__ == "__main__":
    csv_path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else csv_path
    out_path = sys.argv[3] if len(sys.argv) > 3 else "success_vs_state.png"
    plot(csv_path, label, out_path)
