"""
리뷰 지적 반영 -- 두 가지 핵심 모델 비교 추가.

1. M_combined: categorical(backlash) + transmission state 를 같이 넣었을 때,
   M_state 단독보다 pseudo R^2가 유의미하게 오르는지 확인.
   안 오르면(0.388->0.39 정도) backlash 정보가 거의 다 transmission state
   안에 흡수됐다는 뜻 -- "실제로는 하나의 축(realized exposure)만 있으면
   충분하다"는 강한 논문 메시지.
   오르면(0.388->0.47 등) backlash가 state로 설명 안 되는 별도 정보를
   갖고 있다는 뜻 -- 두 축을 다 논문에 넣어야 함.

2. Generic trajectory baseline: transmission-specific state(contact_ratio,
   reversal_rate 등)가 아니라, 그냥 흔한 trajectory summary(action 크기,
   TV, 속도 RMS 등)로도 비슷하게 설명이 되는지 확인. 이게 이겨야
   "transmission-specific 정보가 진짜 유효하다"고 주장할 수 있음.
   (주의: 지금 diagnostic CSV에는 generic feature가 없어서, 이 스크립트는
   컬럼이 있으면만 실행하고 없으면 스킵 -- 다음 스윕에서 로깅 추가 필요)
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit(y, X, label):
    X = sm.add_constant(X)
    model = sm.Logit(y, X).fit(disp=0)
    print(f"  [{label}] pseudo R^2 = {model.prsquared:.4f}, log-likelihood = {model.llf:.2f}")
    return model


def analyze(csv_path, label):
    df = pd.read_csv(csv_path)
    if "true_success" not in df.columns:
        print(f"경고: {csv_path}에 true_success 없음 -- 구버전 CSV, 스킵")
        return
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)
    y = df["success"]

    state_vars = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
    X_state = (df[state_vars] - df[state_vars].mean()) / df[state_vars].std()

    print(f"\n{'='*70}\n{label} (n={len(df)})\n{'='*70}")

    m_state = fit(y, X_state, "M_state: transmission state 단독")

    cat_dummies = pd.get_dummies(df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
    m_combined = fit(y, pd.concat([cat_dummies, X_state], axis=1), "M_combined: backlash(categorical) + state")

    delta_r2 = m_combined.prsquared - m_state.prsquared
    print(f"\n  M_state pseudo R^2 = {m_state.prsquared:.4f}")
    print(f"  M_combined pseudo R^2 = {m_combined.prsquared:.4f}")
    print(f"  차이(delta) = {delta_r2:.4f}")
    if delta_r2 < 0.02:
        print("  -> backlash 정보가 거의 다 state 안에 흡수됨 (state만으로 충분하다는 강한 증거)")
    else:
        print("  -> backlash가 state로 설명 안 되는 별도 정보를 어느 정도 가짐")

    # Likelihood ratio test: backlash 추가가 통계적으로 유의한 개선인지
    lr_stat = 2 * (m_combined.llf - m_state.llf)
    from scipy import stats
    df_diff = m_combined.df_model - m_state.df_model
    p_value = 1 - stats.chi2.cdf(lr_stat, df_diff)
    print(f"  Likelihood ratio test: LR={lr_stat:.2f}, df={df_diff}, p={p_value:.4f}")
    print(f"  (p<0.05면 backlash 추가가 통계적으로 유의미한 개선)")

    # generic trajectory feature가 있으면 같이 비교(현재 CSV엔 없을 가능성 높음)
    generic_vars = ["action_total_variation", "mean_action_magnitude", "joint_vel_rms", "ee_path_length"]
    available_generic = [v for v in generic_vars if v in df.columns]
    if available_generic:
        X_generic = (df[available_generic] - df[available_generic].mean()) / df[available_generic].std()
        m_generic = fit(y, X_generic, f"M_generic: {available_generic}")
        print(f"\n  M_generic pseudo R^2 = {m_generic.prsquared:.4f} vs M_state pseudo R^2 = {m_state.prsquared:.4f}")
    else:
        print(f"\n  (generic trajectory feature 컬럼 없음 -- 다음 스윕에서 로깅 추가 필요: {generic_vars})")


if __name__ == "__main__":
    csv_path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else csv_path
    analyze(csv_path, label)
