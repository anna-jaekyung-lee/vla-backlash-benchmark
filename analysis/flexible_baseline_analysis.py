"""
리뷰 지적 반영 -- flexible backlash baseline vs transmission state 모델 공정 비교.

핵심 수정사항:
1. success label을 n_steps<720 proxy가 아니라 true_success(env가 실제 보고한 값)로 교체.
2. backlash_rad 선형항 하나가 아니라:
   - M0: intercept only
   - MB_linear: backlash_rad 선형 (기존, 불공정했던 비교)
   - MB_flex: I(backlash>0) + log(backlash+eps)  (0/degraded discontinuity + 로그스케일 크기)
   - MB_cat: backlash_rad를 categorical(더미변수)로
   를 전부 비교.
3. Nominal(backlash=0) 제외하고 degraded 구간에서만 다시 비교 (state model이 단순히
   "nominal vs degraded"만 구분해서 쉽게 이긴 게 아닌지 확인).
4. reversal_count 대신 reversal_rate(episode 길이로 정규화) 사용 -- raw count는
   실패해서 길어진 episode일수록 커지는 outcome leakage 소지가 있었음.
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def fit_and_report(y, X, label):
    X = sm.add_constant(X)
    model = sm.Logit(y, X).fit(disp=0)
    print(f"  [{label}] pseudo R^2 = {model.prsquared:.4f}, log-likelihood = {model.llf:.2f}")
    return model


def analyze(csv_path, label):
    df = pd.read_csv(csv_path)

    if "true_success" not in df.columns:
        print(f"경고: {csv_path}에 true_success 컬럼이 없음 -- 구버전 CSV로 보임, 스킵")
        return
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)

    print(f"\n{'='*70}\n{label} (n={len(df)} episodes, 진짜 success label 사용)\n{'='*70}")
    print(f"success rate 분포: {df['success'].mean():.3f}")
    print(f"backlash_rad별 episode 수:\n{df['backlash_rad'].value_counts().sort_index()}")

    # --- 전체 데이터(nominal 포함) ---
    print("\n--- [전체 데이터: nominal 포함] ---")

    y = df["success"]
    m0 = fit_and_report(y, pd.DataFrame(index=df.index), "M0: intercept only")

    mb_linear = fit_and_report(y, df[["backlash_rad"]], "MB_linear: backlash_rad 선형")

    df["backlash_gt0"] = (df["backlash_rad"] > 0).astype(int)
    df["log_backlash"] = np.log(df["backlash_rad"] + 1e-4)
    mb_flex = fit_and_report(y, df[["backlash_gt0", "log_backlash"]], "MB_flex: I(b>0)+log(b+eps)")

    cat_dummies = pd.get_dummies(df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
    mb_cat = fit_and_report(y, cat_dummies, "MB_cat: categorical(backlash)")

    state_vars = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
    X_state = (df[state_vars] - df[state_vars].mean()) / df[state_vars].std()
    m_state = fit_and_report(y, X_state, "M_state: transmission state (표준화)")

    # --- nominal 제외, degraded(b>0)만 ---
    print("\n--- [nominal 제외: backlash>0 데이터만] ---")
    df_deg = df[df["backlash_rad"] > 0].copy()
    if len(df_deg) < 10 or df_deg["success"].nunique() < 2:
        print("  (표본 부족 또는 success가 한 쪽 값밖에 없음 -- 스킵)")
        return

    y_deg = df_deg["success"]
    mb_cat_deg = fit_and_report(
        y_deg, pd.get_dummies(df_deg["backlash_rad"], prefix="bl", drop_first=True).astype(float),
        "MB_cat (nominal 제외): categorical(backlash)"
    )
    X_state_deg = (df_deg[state_vars] - df_deg[state_vars].mean()) / df_deg[state_vars].std()
    m_state_deg = fit_and_report(y_deg, X_state_deg, "M_state (nominal 제외): transmission state")

    print(f"\n  핵심 비교(nominal 제외): categorical backlash pseudo R^2={mb_cat_deg.prsquared:.4f} "
          f"vs state pseudo R^2={m_state_deg.prsquared:.4f}")
    print("  (state가 여전히 크면, 단순 nominal/degraded 구분 때문이 아니라는 뜻)")

    return {
        "m0": m0, "mb_linear": mb_linear, "mb_flex": mb_flex, "mb_cat": mb_cat, "m_state": m_state,
        "mb_cat_deg": mb_cat_deg, "m_state_deg": m_state_deg,
    }


if __name__ == "__main__":
    csv_path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else csv_path
    analyze(csv_path, label)
