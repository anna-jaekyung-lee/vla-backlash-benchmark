"""
리뷰 지적(Priority 2) 반영 -- causal mediation 분석.

지금까지는 n_action_steps -> success 관계만 봤음(diagnostic 없이).
이번엔 diagnostic이 포함된 causal intervention 데이터로:
  1. n_action_steps -> reversal_rate 관계 확인 (첫 단계: 개입이 매개변수를 바꾸는가)
  2. reversal_rate -> success 관계 확인 (둘째 단계: 매개변수가 결과를 바꾸는가)
  3. n_action_steps를 통제한 상태에서 reversal_rate가 여전히 success를 설명하는지
     (mediation이 있으면, n_action_steps의 효과 대부분이 reversal_rate를 거쳐 감)
  4. generic feature(action 크기 등)를 같이 넣어도 reversal_rate 효과가 남는지
     -> 남으면 reversal_rate가 진짜 mechanism에 가까움, 사라지면 marker에 가까움
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def analyze(csv_path, label):
    df = pd.read_csv(csv_path)
    if "true_success" not in df.columns:
        print(f"경고: {csv_path}에 true_success 없음, 스킵")
        return
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)

    print(f"\n{'='*70}\n{label} (n={len(df)}) -- Causal mediation 분석\n{'='*70}")

    # n_action_steps는 컬럼에 없을 수 있음 -- 별도로 로그 파싱해서 넣어줘야 할 수도 있음
    if "n_action_steps" not in df.columns:
        print("  경고: n_action_steps 컬럼이 CSV에 없음. rollout_policy.py 실행 시 --n-action-steps 값을")
        print("  diagnostic row에 기록하도록 코드 추가가 필요함 -- 지금은 파일명/외부 정보로 유추해야 함.")
        return

    # Step 1: n_action_steps -> reversal_rate (OLS, reversal_rate는 연속값)
    print("\n--- Step 1: n_action_steps -> reversal_rate ---")
    X1 = sm.add_constant(df[["n_action_steps"]])
    m1 = sm.OLS(df["reversal_rate"], X1).fit()
    print(m1.summary().tables[1])

    # Step 2: reversal_rate -> success (backlash, n_action_steps 통제)
    print("\n--- Step 2: reversal_rate -> success (n_action_steps 통제) ---")
    X2 = sm.add_constant(df[["n_action_steps", "reversal_rate"]])
    m2 = sm.Logit(df["success"], X2).fit(disp=0)
    print(m2.summary().tables[1])

    # Step 3: n_action_steps 단독 효과 vs reversal_rate 넣었을 때 효과 축소 여부
    print("\n--- Step 3: n_action_steps 단독 효과(mediation 전) ---")
    X3 = sm.add_constant(df[["n_action_steps"]])
    m3 = sm.Logit(df["success"], X3).fit(disp=0)
    print(m3.summary().tables[1])

    coef_direct_before = m3.params["n_action_steps"]
    coef_direct_after = m2.params["n_action_steps"]
    print(f"\n  n_action_steps 계수: mediation 전={coef_direct_before:.4f}, reversal_rate 통제 후={coef_direct_after:.4f}")
    reduction = 1 - abs(coef_direct_after) / abs(coef_direct_before) if coef_direct_before != 0 else float("nan")
    print(f"  계수 감소율: {reduction*100:.1f}% (감소율이 크면 mediation 강함 -- n_action_steps 효과 대부분이 reversal_rate를 거쳐 감)")

    # Step 4: generic feature 통제 후에도 reversal_rate가 남는지
    generic_vars = [c for c in ["mean_action_magnitude", "action_total_variation", "joint_vel_rms"] if c in df.columns]
    if generic_vars:
        print(f"\n--- Step 4: generic feature({generic_vars}) 통제 후 reversal_rate 잔존 효과 ---")
        X4 = sm.add_constant(df[["reversal_rate"] + generic_vars])
        m4 = sm.Logit(df["success"], X4).fit(disp=0)
        print(m4.summary().tables[1])
        p_rev = m4.pvalues["reversal_rate"]
        if p_rev < 0.05:
            print(f"\n  reversal_rate가 generic feature 통제 후에도 유의(p={p_rev:.4f}) -> mechanism에 가까움")
        else:
            print(f"\n  reversal_rate가 generic feature 통제 후 유의하지 않음(p={p_rev:.4f}) -> marker에 가까움")
    else:
        print("\n  (generic feature 컬럼 없음 -- Step 4 스킵)")


if __name__ == "__main__":
    csv_path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else csv_path
    analyze(csv_path, label)
