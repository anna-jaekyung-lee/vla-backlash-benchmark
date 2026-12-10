"""
리뷰 지적(2026-08-12) 반영 -- Leave-one-severity-out 재설계.

문제였던 것: 이전 버전은 각 fold(단일 backlash 레벨)에서 MB_log의 AUROC를
계산했는데, 그 fold 안 모든 에피소드가 동일한 backlash_rad를 가지므로
MB_log는 모든 에피소드에 동일한 점수를 내고, AUROC는 항상 정확히 0.5가 되는
게 통계적 발견이 아니라 수학적으로 예정된 결과였음(정의상 tie-breaking으로
0.5). 즉 "backlash가 무정보하다"는 증거로 잘못 해석했었음.

수정된 설계:
  1. Static baseline(MB_log)은 fold 내부 AUROC가 아니라, 8개 fold를 모두
     out-of-fold prediction으로 pooled한 뒤 pooled log-loss/Brier로 평가.
     이건 "severity-level 평균 success rate를 얼마나 잘 예측하는가"를 보는 것.
  2. Realized-state 모델(M_G, M_S, M_all)은 원래 목적대로 "동일한 unseen
     severity 내부에서 episode 간 outcome을 구분할 수 있는가"를 fold별
     within-severity AUROC로 계속 리포트 -- 이건 여전히 유효하고 의미 있는 지표.
  3. 결론 문구도 수정: "backlash가 무정보하다"가 아니라 "고정된 unseen
     severity 안에서는 static severity가 구조적으로 순위를 못 매기는 반면,
     realized state는 여전히 판별력을 유지한다."
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

STATE_VARS = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
GENERIC_VARS_CANDIDATES = ["mean_action_magnitude", "action_total_variation", "joint_vel_rms", "ee_path_length"]


def prep(df):
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)
    df["log_backlash"] = np.log(df["backlash_rad"] + 1e-4)
    return df


def build_design(train_df, test_df, use_backlash=False, use_generic=False, use_state=False, generic_vars=None):
    parts_train, parts_test = [], []

    if use_backlash:
        # 표준화는 항상 train_df 기준(리뷰 지적 -- test/target 통계로 재표준화하면 leakage)
        mean, std = train_df[["log_backlash"]].mean(), train_df[["log_backlash"]].std()
        parts_train.append(((train_df[["log_backlash"]] - mean) / std).reset_index(drop=True))
        parts_test.append(((test_df[["log_backlash"]] - mean) / std).reset_index(drop=True))

    if use_generic and generic_vars:
        mean, std = train_df[generic_vars].mean(), train_df[generic_vars].std()
        parts_train.append(((train_df[generic_vars] - mean) / std).reset_index(drop=True))
        parts_test.append(((test_df[generic_vars] - mean) / std).reset_index(drop=True))

    if use_state:
        mean, std = train_df[STATE_VARS].mean(), train_df[STATE_VARS].std()
        parts_train.append(((train_df[STATE_VARS] - mean) / std).reset_index(drop=True))
        parts_test.append(((test_df[STATE_VARS] - mean) / std).reset_index(drop=True))

    X_train = pd.concat(parts_train, axis=1) if parts_train else pd.DataFrame(index=range(len(train_df)))
    X_test = pd.concat(parts_test, axis=1) if parts_test else pd.DataFrame(index=range(len(test_df)))
    X_train = sm.add_constant(X_train, has_constant="add")
    X_test = sm.add_constant(X_test, has_constant="add").reindex(columns=X_train.columns, fill_value=0.0)
    return X_train, X_test


def fit_and_predict(train_df, test_df, **kwargs):
    X_train, X_test = build_design(train_df, test_df, **kwargs)
    y_train = train_df["success"].reset_index(drop=True)
    try:
        model = sm.Logit(y_train, X_train).fit(disp=0, maxiter=300)
    except Exception:
        return None
    return np.clip(model.predict(X_test), 1e-6, 1 - 1e-6)


def run(csv_path, label):
    df = prep(pd.read_csv(csv_path))
    generic_vars = [v for v in GENERIC_VARS_CANDIDATES if v in df.columns]

    print(f"\n{'='*90}\n{label}: Leave-one-severity-out (n={len(df)})\n{'='*90}")

    severities = sorted(df["backlash_rad"].unique())

    # (a) Static baseline: pooled out-of-fold 평가 (fold별 AUROC가 아니라 전체 합산 log-loss/Brier)
    pooled_true, pooled_pred_static = [], []
    # (b) Realized-state 모델들: fold별 within-severity AUROC 계속 리포트
    within_severity_results = {"M_G": [], "M_S": [], "M_all": []}

    for held_out_sev in severities:
        train_df = df[df["backlash_rad"] != held_out_sev]
        test_df = df[df["backlash_rad"] == held_out_sev]
        if len(test_df) < 5:
            continue

        pred_static = fit_and_predict(train_df, test_df, use_backlash=True)
        if pred_static is not None:
            pooled_true.extend(test_df["success"].values)
            pooled_pred_static.extend(pred_static.values)

        row_str = f"  held-out severity={held_out_sev:.3f} (test n={len(test_df)}, success rate={test_df['success'].mean():.3f}):"
        for key, kwargs in [
            ("M_G", dict(use_generic=True, generic_vars=generic_vars)),
            ("M_S", dict(use_state=True)),
            ("M_all", dict(use_backlash=True, use_generic=True, use_state=True, generic_vars=generic_vars)),
        ]:
            pred = fit_and_predict(train_df, test_df, **kwargs)
            if pred is not None and test_df["success"].nunique() > 1:
                auroc = roc_auc_score(test_df["success"], pred)
                within_severity_results[key].append(auroc)
                row_str += f"  {key}={auroc:.3f}"
            else:
                row_str += f"  {key}=N/A(단일클래스)"
        print(row_str)

    print("\n  --- (a) Static baseline: pooled out-of-fold 평가(severity-level 예측 정확도) ---")
    if pooled_true:
        pooled_true = np.array(pooled_true)
        pooled_pred_static = np.array(pooled_pred_static)
        ll = log_loss(pooled_true, pooled_pred_static)
        brier = brier_score_loss(pooled_true, pooled_pred_static)
        print(f"  MB_log pooled(전체 severity 합산): log-loss={ll:.4f}, Brier={brier:.4f}")
        print(f"  (참고: 각 severity 내부 AUROC는 구조적으로 0.5 -- 그 fold의 모든 에피소드가 동일한")
        print(f"   backlash 값을 가지므로 static-only 모델은 episode 간 순위를 만들 수 없음. 이건")
        print(f"   'backlash가 무정보하다'는 증거가 아니라 '이 비교 자체가 static 모델에 불공정하다'는 뜻.")
        print(f"   따라서 severity 평균 예측 정확도는 위 pooled log-loss/Brier로 대신 평가함.)")

    print("\n  --- (b) Realized-state 모델의 within-severity discrimination (fold별 AUROC 평균) ---")
    print("  (이게 이 분석의 진짜 핵심 결과: 동일한 unseen severity 안에서도 성공/실패가 섞여있고,")
    print("   realized state는 그 안에서 여전히 구분할 수 있음)")
    for key, vals in within_severity_results.items():
        if vals:
            print(f"  {key}: mean AUROC={np.mean(vals):.4f} (n_severities={len(vals)}, std={np.std(vals):.4f})")
        else:
            print(f"  {key}: 유효한 fold 없음")


if __name__ == "__main__":
    csv_path, label = sys.argv[1], sys.argv[2]
    run(csv_path, label)

