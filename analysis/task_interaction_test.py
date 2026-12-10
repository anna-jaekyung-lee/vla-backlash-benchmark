"""
리뷰 지적 반영(우선순위 4번) -- Task x transmission-state interaction 검정.

"SCENE3에서는 reversal_rate가 강하게 유의(p<0.001)했고 SCENE4에서는 약했다"는
관찰만으로는 "task마다 mechanism이 다르다"고 주장할 수 없음(각 그룹에서
따로 유의성을 본 것일 뿐, 두 그룹의 계수가 서로 다르다는 직접적 증거가 아님).

두 task를 합쳐서 interaction term을 넣고 likelihood-ratio test로 검정해야
"The importance of transmission reversals differs significantly across tasks"
라는 주장이 가능해짐.
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def load_and_prep(csv_path, task_label):
    df = pd.read_csv(csv_path)
    if "true_success" not in df.columns:
        raise ValueError(f"{csv_path}에 true_success 없음 -- v2 이상 CSV 필요")
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)
    df["task"] = task_label
    return df


def interaction_test(csv_path_a, label_a, csv_path_b, label_b):
    df_a = load_and_prep(csv_path_a, label_a)
    df_b = load_and_prep(csv_path_b, label_b)
    df = pd.concat([df_a, df_b], ignore_index=True)

    state_vars = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
    X_state = (df[state_vars] - df[state_vars].mean()) / df[state_vars].std()
    df["task_dummy"] = (df["task"] == label_b).astype(int)  # 0=A, 1=B

    y = df["success"]

    # M_no_interaction: task + state (덧셈만, interaction 없음)
    X_no_int = pd.concat([df[["task_dummy"]], X_state], axis=1)
    X_no_int = sm.add_constant(X_no_int)
    m_no_int = sm.Logit(y, X_no_int).fit(disp=0)

    # M_interaction: task + state + task*state (전부)
    X_int = X_no_int.copy()
    for col in state_vars:
        X_int[f"task_x_{col}"] = df["task_dummy"] * X_state[col]
    m_int = sm.Logit(y, X_int).fit(disp=0)

    lr_stat = 2 * (m_int.llf - m_no_int.llf)
    df_diff = m_int.df_model - m_no_int.df_model
    p_value = 1 - stats.chi2.cdf(lr_stat, df_diff)

    print(f"\n{'='*70}\nTask interaction test: {label_a} (n={len(df_a)}) vs {label_b} (n={len(df_b)})\n{'='*70}")
    print(f"M_no_interaction pseudo R^2 = {m_no_int.prsquared:.4f}, log-likelihood = {m_no_int.llf:.2f}")
    print(f"M_interaction    pseudo R^2 = {m_int.prsquared:.4f}, log-likelihood = {m_int.llf:.2f}")
    print(f"\nLikelihood ratio test (H0: interaction=0):")
    print(f"  LR statistic = {lr_stat:.2f}, df = {df_diff}, p-value = {p_value:.4f}")
    if p_value < 0.05:
        print(f"  -> 유의함(p<0.05): task마다 transmission state의 영향력이 통계적으로 다르다는 증거")
    else:
        print(f"  -> 유의하지 않음: 두 task의 mechanism이 다르다고 주장하기엔 증거 부족")

    print(f"\n각 interaction term별 개별 계수(어느 변수가 task-dependent인지):")
    print(m_int.summary().tables[1])

    return m_no_int, m_int, p_value


if __name__ == "__main__":
    csv_a, label_a, csv_b, label_b = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    interaction_test(csv_a, label_a, csv_b, label_b)
