"""
리뷰 지적(가장 큰 문제 4) 반영 -- multicollinearity/VIF 체크 + bootstrap 계수 안정성.

지금까지 계수 크기(reversal_rate=-4.68 등)를 직접 비교해왔는데, 리뷰어가
지적한 대로 다음을 먼저 확인해야 계수 해석이 안전함:
  - correlation matrix (변수들끼리 얼마나 겹치는 정보를 담고 있는지)
  - VIF (Variance Inflation Factor, 10 넘으면 심각한 다중공선성)
  - bootstrap으로 계수가 resampling에도 안정적인지(부호가 뒤집히지 않는지)
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def analyze(csv_path, label, n_bootstrap=200):
    df = pd.read_csv(csv_path)
    if "true_success" not in df.columns:
        print(f"경고: {csv_path}에 true_success 없음, 스킵")
        return
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)

    state_vars = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
    X_raw = df[state_vars].copy()

    print(f"\n{'='*70}\n{label} (n={len(df)}) -- Multicollinearity 체크\n{'='*70}")

    print("\n--- Correlation matrix ---")
    print(X_raw.corr().round(3))

    print("\n--- VIF (10 넘으면 심각한 다중공선성) ---")
    X_vif = sm.add_constant(X_raw)
    for i, col in enumerate(X_vif.columns):
        if col == "const":
            continue
        vif = variance_inflation_factor(X_vif.values, i)
        flag = " <-- 주의(VIF>5)" if vif > 5 else ""
        print(f"  {col}: VIF = {vif:.2f}{flag}")

    print(f"\n--- Bootstrap 계수 안정성 (n_bootstrap={n_bootstrap}) ---")
    X_std = (X_raw - X_raw.mean()) / X_raw.std()
    y = df["success"].values
    X_std_arr = sm.add_constant(X_std).values
    coef_names = ["const"] + state_vars

    boot_coefs = []
    rng = np.random.default_rng(0)
    n = len(df)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y[idx]
        X_b = X_std_arr[idx]
        if len(np.unique(y_b)) < 2:
            continue
        try:
            model_b = sm.Logit(y_b, X_b).fit(disp=0, maxiter=100)
            boot_coefs.append(model_b.params)
        except Exception:
            continue

    boot_coefs = np.array(boot_coefs)
    print(f"  성공한 bootstrap 반복: {len(boot_coefs)}/{n_bootstrap}")
    for i, name in enumerate(coef_names):
        vals = boot_coefs[:, i]
        ci_low, ci_high = np.percentile(vals, [2.5, 97.5])
        sign_flip_rate = np.mean(np.sign(vals) != np.sign(np.median(vals)))
        flag = " <-- 부호 불안정!" if sign_flip_rate > 0.05 else ""
        print(f"  {name}: median={np.median(vals):.3f}, 95% CI=[{ci_low:.3f}, {ci_high:.3f}], "
              f"부호뒤집힘비율={sign_flip_rate:.3f}{flag}")


if __name__ == "__main__":
    csv_path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else csv_path
    analyze(csv_path, label)
