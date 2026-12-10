"""
리뷰 지적(Priority 1) 반영 -- 진짜 held-out prediction.

지금까지는 in-sample pseudo R^2(설명력)만 봤음. 이번엔:
  1. replicate1(v3 데이터)로 모델을 fit
  2. replicate2(완전히 별도 세션에서 수집된 데이터)는 fit에 전혀 안 씀
  3. replicate2에서 held-out log loss, AUROC로 세 모델(MB_cat, M_state, M_combined)을 평가

이게 되어야 "transmission state가 unseen rollout에서도 static parameter보다
예측을 잘 한다"는 주장이 가능해짐 (in-sample 설명력과는 다른 주장).
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import log_loss, roc_auc_score


def prep(df):
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)
    return df


def fit_predict_eval(train_df, test_df, feature_cols, label, use_categorical_backlash=False):
    y_train = train_df["success"]
    y_test = test_df["success"]

    if use_categorical_backlash:
        train_dummies = pd.get_dummies(train_df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
        test_dummies = pd.get_dummies(test_df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
        test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0.0)
        X_train, X_test = train_dummies, test_dummies
    else:
        mean, std = train_df[feature_cols].mean(), train_df[feature_cols].std()
        X_train = (train_df[feature_cols] - mean) / std
        X_test = (test_df[feature_cols] - mean) / std

    X_train = sm.add_constant(X_train)
    X_test = sm.add_constant(X_test, has_constant="add")
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    try:
        model = sm.Logit(y_train, X_train).fit(disp=0, maxiter=200)
    except Exception as e:
        print(f"  [{label}] fit 실패: {e}")
        return None

    pred_proba = model.predict(X_test)
    pred_proba = np.clip(pred_proba, 1e-6, 1 - 1e-6)

    ll = log_loss(y_test, pred_proba)
    try:
        auroc = roc_auc_score(y_test, pred_proba)
    except ValueError:
        auroc = float("nan")

    print(f"  [{label}] held-out log-loss = {ll:.4f}, AUROC = {auroc:.4f}  (train n={len(train_df)}, test n={len(test_df)})")
    return {"model": model, "log_loss": ll, "auroc": auroc}


def run(train_csv, test_csv, label):
    train_df = prep(pd.read_csv(train_csv))
    test_df = prep(pd.read_csv(test_csv))

    print(f"\n{'='*70}\n{label}: held-out prediction (train={train_csv}, test={test_csv})\n{'='*70}")

    state_vars = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]

    fit_predict_eval(train_df, test_df, None, "MB_cat (categorical backlash)", use_categorical_backlash=True)
    fit_predict_eval(train_df, test_df, state_vars, "M_state (transmission state)")

    train_dummies = pd.get_dummies(train_df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
    test_dummies = pd.get_dummies(test_df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
    test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0.0)
    mean, std = train_df[state_vars].mean(), train_df[state_vars].std()
    X_train_state = (train_df[state_vars] - mean) / std
    X_test_state = (test_df[state_vars] - mean) / std
    X_train = pd.concat([train_dummies.reset_index(drop=True), X_train_state.reset_index(drop=True)], axis=1)
    X_test = pd.concat([test_dummies.reset_index(drop=True), X_test_state.reset_index(drop=True)], axis=1)
    X_train = sm.add_constant(X_train)
    X_test = sm.add_constant(X_test, has_constant="add").reindex(columns=X_train.columns, fill_value=0.0)
    try:
        model_c = sm.Logit(train_df["success"].reset_index(drop=True), X_train).fit(disp=0, maxiter=200)
        pred = np.clip(model_c.predict(X_test), 1e-6, 1 - 1e-6)
        ll_c = log_loss(test_df["success"], pred)
        try:
            auroc_c = roc_auc_score(test_df["success"], pred)
        except ValueError:
            auroc_c = float("nan")
        print(f"  [M_combined (backlash+state)] held-out log-loss = {ll_c:.4f}, AUROC = {auroc_c:.4f}")
    except Exception as e:
        print(f"  [M_combined] fit 실패: {e}")

    print("\n  (log-loss는 낮을수록, AUROC는 1에 가까울수록 좋음. Random baseline AUROC=0.5)")


if __name__ == "__main__":
    train_csv, test_csv, label = sys.argv[1], sys.argv[2], sys.argv[3]
    run(train_csv, test_csv, label)
