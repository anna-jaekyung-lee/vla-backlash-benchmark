"""
Episode-level logistic regression.

목적: backlash_rad(intervention parameter)가 아니라, 정책이 실제로 겪은
transmission state(diagnostic variable)가 success를 얼마나 잘 설명하는지 확인.

리뷰 지적 반영: "nominal backlash parameter보다 transmission state가
performance를 더 잘 설명한다"는 가설을 통계적으로 검증하는 게 목표.
"""
import sys
import pandas as pd
import numpy as np
import statsmodels.api as sm

def analyze(csv_path, label):
    df = pd.read_csv(csv_path)
    df = df[df["backlash_rad"] > 0].copy()  # backlash=0은 intervention 자체가 없어서 state variable이 전부 0 -> 회귀 왜곡
    df["success"] = (df["n_steps"] < 720).astype(int)  # timeout 아니면 success로 근사

    predictors = [
        "mean_abs_relative_displacement",
        "reversal_count",
        "contact_ratio",
        "mean_abs_transmitted_torque",
    ]
    X = df[predictors].copy()
    # 스케일이 서로 많이 달라서(displacement는 0~0.5, torque는 0~20, reversal은 0~400) 표준화
    X = (X - X.mean()) / X.std()
    X = sm.add_constant(X)
    y = df["success"]

    print(f"\n{'='*60}\n{label} (n={len(df)} episodes)\n{'='*60}")

    model = sm.Logit(y, X).fit(disp=0)
    print(model.summary())

    # backlash_rad만 단독으로 넣었을 때의 pseudo R^2와 비교 (베이스라인)
    X_backlash_only = sm.add_constant((df[["backlash_rad"]] - df["backlash_rad"].mean()) / df["backlash_rad"].std())
    model_backlash = sm.Logit(y, X_backlash_only).fit(disp=0)

    print(f"\n--- 비교 ---")
    print(f"backlash_rad 단독 모델 pseudo R^2: {model_backlash.prsquared:.4f}")
    print(f"transmission state 모델 pseudo R^2: {model.prsquared:.4f}")
    print(f"(state 모델이 더 크면, backlash_rad보다 transmission state가 success를 더 잘 설명한다는 뜻)")

    return model


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python episode_regression.py <csv_path> [label]")
        sys.exit(1)
    csv_path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else csv_path
    analyze(csv_path, label)
