"""
리뷰 지적(5순위, 그러나 originality의 핵심은 아니고 부가 결과) --
Prefix-K 분석.

Full-episode feature(reversal_count, contact_ratio 등)는 "이미 실패해서
허우적거린 뒤의 행동"까지 포함하는 post-treatment 변수일 수 있음.
prefix-K(첫 K스텝만)로 계산하면 이 우려가 줄어듦 -- 특히 K가 짧을수록
"아직 결과를 모르는 시점"에 가까워짐.

목표: prefix-K state로도 success 예측력이 유지되는지, 그리고 K가 커질수록
(더 많은 정보 = post-treatment 오염 위험도 커짐) 예측력이 어떻게 변하는지.
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit(y, X, label):
    X = sm.add_constant(X)
    try:
        model = sm.Logit(y, X).fit(disp=0)
        print(f"  [{label}] pseudo R^2 = {model.prsquared:.4f}  (n={len(y)})")
        return model
    except Exception as e:
        print(f"  [{label}] 적합 실패: {e}")
        return None


def analyze(csv_path, label):
    df = pd.read_csv(csv_path)
    if "true_success" not in df.columns:
        print(f"경고: {csv_path}에 true_success 없음, 스킵")
        return
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)
    y = df["success"]

    print(f"\n{'='*70}\n{label} (n={len(df)}) -- Prefix-K 분석\n{'='*70}")

    # full-episode 기준 (비교용)
    full_vars = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
    if all(v in df.columns for v in full_vars):
        X_full = (df[full_vars] - df[full_vars].mean()) / df[full_vars].std()
        fit(y, X_full, "Full-episode state (post-treatment 위험 있음)")

    for K in (50, 100, 200):
        cols = [f"prefix{K}_{v}" for v in full_vars]
        available = [c for c in cols if c in df.columns]
        if len(available) < len(cols):
            print(f"  prefix{K}: 컬럼 일부 없음({[c for c in cols if c not in df.columns]}), 스킵")
            continue
        # episode가 K보다 짧아서 prefix가 없는(NaN) 행은 제외
        sub = df.dropna(subset=available)
        if len(sub) < 20:
            print(f"  prefix{K}: 유효 표본 부족(n={len(sub)}), 스킵")
            continue
        X_prefix = (sub[available] - sub[available].mean()) / sub[available].std()
        fit(sub["success"], X_prefix, f"Prefix-{K} state (n={len(sub)})")



if __name__ == "__main__":
    csv_path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else csv_path
    analyze(csv_path, label)
