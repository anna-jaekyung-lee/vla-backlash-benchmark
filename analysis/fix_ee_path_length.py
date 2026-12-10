"""Apply the paper's definition of ee_path_length to CSVs logged by the pre-fix wrapper.

Background (docs/development-log.md, item 13): the fix that changed ee_path_length from a
cumulative sum to a per-step mean reached the code, but most data files were collected with an
older copy of the wrapper and still hold the cumulative value. Because
    per_step = cumulative / (n_steps - 1)
holds exactly (verified to 1e-16 on the one file logged with the fixed code), the per-step
feature can be recovered without re-collecting anything.

Files that already contain `ee_path_length_cumulative` were logged with the fixed code and are
copied unchanged. In converted files the original value is kept as `ee_path_length_cumulative`.

Usage:  python fix_ee_path_length.py <in_dir> <out_dir>
"""
import os, sys, glob
import pandas as pd

in_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
for path in sorted(glob.glob(os.path.join(in_dir, "*.csv"))):
    df = pd.read_csv(path)
    name = os.path.basename(path)
    if "ee_path_length" not in df.columns or "ee_path_length_cumulative" in df.columns:
        df.to_csv(os.path.join(out_dir, name), index=False)
        print(f"  unchanged  {name}")
        continue
    df["ee_path_length_cumulative"] = df["ee_path_length"]
    df["ee_path_length"] = df["ee_path_length_cumulative"] / (df["n_steps"] - 1)
    for k in (50, 100, 200):
        col = f"prefix{k}_ee_path_length"
        if col in df.columns:
            df[f"{col}_cumulative"] = df[col]
            df[col] = df[col] / (df[f"prefix{k}_n_steps"] - 1)
    df.to_csv(os.path.join(out_dir, name), index=False)
    print(f"  converted  {name}  (median per-step ee_path_length {df['ee_path_length'].median():.4f} m)")
