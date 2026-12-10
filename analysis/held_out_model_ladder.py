"""
리뷰 지적(6, 7번) 반영 -- Held-out model ladder + 다중 지표 + bootstrap CI.

6개 모델을 같은 held-out test session에서 비교:
  M_B   : backlash(categorical)만
  M_G   : generic trajectory feature만
  M_S   : transmission-specific state만
  M_BG  : backlash + generic
  M_BS  : backlash + state
  M_all : backlash + generic + state

핵심 비교: M_G vs M_all, M_BG vs M_all
  -> transmission state가 generic feature가 이미 가진 정보에 추가 정보를 주는지

지표: AUROC, AUPRC(prevalence와 함께 표시), log-loss, Brier score.
모델 쌍 차이는 paired bootstrap(에피소드 단위 resample)으로 CI 계산.
"""
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss


STATE_VARS_BASE = ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]
GENERIC_VARS_BASE = ["mean_action_magnitude", "action_total_variation", "joint_vel_rms", "ee_path_length"]

# prefix_k=None이면 full-episode 컬럼(STATE_VARS_BASE 그대로), 정수면 prefix{k}_ 접두어 버전을 씀
STATE_VARS = STATE_VARS_BASE
GENERIC_VARS_CANDIDATES = GENERIC_VARS_BASE


def set_prefix(prefix_k):
    """전역 STATE_VARS/GENERIC_VARS_CANDIDATES를 prefix-K 버전으로 전환.
    None이면 full-episode(접두어 없음) 버전으로 되돌림."""
    global STATE_VARS, GENERIC_VARS_CANDIDATES
    if prefix_k is None:
        STATE_VARS = STATE_VARS_BASE
        GENERIC_VARS_CANDIDATES = GENERIC_VARS_BASE
    else:
        STATE_VARS = [f"prefix{prefix_k}_{v}" for v in STATE_VARS_BASE]
        GENERIC_VARS_CANDIDATES = [f"prefix{prefix_k}_{v}" for v in GENERIC_VARS_BASE]


def prep(df):
    df = df.dropna(subset=["true_success"]).copy()
    df["success"] = df["true_success"].astype(int)
    return df


def build_design(train_df, test_df, use_backlash=False, use_generic=False, use_state=False, generic_vars=None):
    parts_train, parts_test = [], []

    if use_backlash:
        train_dummies = pd.get_dummies(train_df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
        test_dummies = pd.get_dummies(test_df["backlash_rad"], prefix="bl", drop_first=True).astype(float)
        test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0.0)
        parts_train.append(train_dummies.reset_index(drop=True))
        parts_test.append(test_dummies.reset_index(drop=True))

    if use_generic and generic_vars:
        mean, std = train_df[generic_vars].mean(), train_df[generic_vars].std()
        parts_train.append(((train_df[generic_vars] - mean) / std).reset_index(drop=True))
        parts_test.append(((test_df[generic_vars] - mean) / std).reset_index(drop=True))

    if use_state:
        mean, std = train_df[STATE_VARS].mean(), train_df[STATE_VARS].std()
        parts_train.append(((train_df[STATE_VARS] - mean) / std).reset_index(drop=True))
        parts_test.append(((test_df[STATE_VARS] - mean) / std).reset_index(drop=True))

    X_train = pd.concat(parts_train, axis=1) if parts_train else pd.DataFrame(index=train_df.index)
    X_test = pd.concat(parts_test, axis=1) if parts_test else pd.DataFrame(index=test_df.index)
    X_train = sm.add_constant(X_train, has_constant="add")
    X_test = sm.add_constant(X_test, has_constant="add").reindex(columns=X_train.columns, fill_value=0.0)
    return X_train, X_test


def fit_and_eval(train_df, test_df, label, **kwargs):
    X_train, X_test = build_design(train_df, test_df, **kwargs)
    y_train = train_df["success"].reset_index(drop=True)
    y_test = test_df["success"].reset_index(drop=True)

    try:
        model = sm.Logit(y_train, X_train).fit(disp=0, maxiter=300)
    except Exception as e:
        print(f"  [{label}] fit 실패: {e}")
        return None

    pred = np.clip(model.predict(X_test), 1e-6, 1 - 1e-6)

    auroc = roc_auc_score(y_test, pred) if y_test.nunique() > 1 else float("nan")
    auprc = average_precision_score(y_test, pred) if y_test.nunique() > 1 else float("nan")
    ll = log_loss(y_test, pred)
    brier = brier_score_loss(y_test, pred)
    prevalence = y_test.mean()

    print(f"  [{label:30s}] AUROC={auroc:.4f}  AUPRC={auprc:.4f}(prevalence={prevalence:.3f})  "
          f"logloss={ll:.4f}  Brier={brier:.4f}")
    return {"pred": pred.values, "y_test": y_test.values, "auroc": auroc}


def paired_bootstrap_auroc_diff(pred_a, pred_b, y_test, n_boot=1000, seed=0):
    """episode 단위 paired bootstrap으로 AUROC(a) - AUROC(b)의 CI 계산."""
    rng = np.random.default_rng(seed)
    n = len(y_test)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_test[idx]
        if len(np.unique(y_b)) < 2:
            continue
        auroc_a = roc_auc_score(y_b, pred_a[idx])
        auroc_b = roc_auc_score(y_b, pred_b[idx])
        diffs.append(auroc_a - auroc_b)
    diffs = np.array(diffs)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return np.mean(diffs), ci_low, ci_high, len(diffs)


def run(train_csv, test_csv, label, prefix_k=None):
    set_prefix(prefix_k)
    train_df = prep(pd.read_csv(train_csv))
    test_df = prep(pd.read_csv(test_csv))

    generic_vars = [v for v in GENERIC_VARS_CANDIDATES if v in train_df.columns and v in test_df.columns]
    missing_state = [v for v in STATE_VARS if v not in train_df.columns or v not in test_df.columns]

    prefix_label = f"prefix-{prefix_k}" if prefix_k is not None else "full-episode"
    print(f"\n{'='*90}\n{label} [{prefix_label}]: Held-out model ladder (train n={len(train_df)}, test n={len(test_df)})\n{'='*90}")

    if missing_state:
        print(f"  경고: state 컬럼 일부 없음({missing_state}) -- 이 prefix-K는 스킵")
        return
    if generic_vars:
        print(f"  generic feature 사용: {generic_vars}")
    else:
        print("  경고: generic feature 컬럼 없음 -- M_G, M_BG, M_all이 state-only로 대체됨")

    results = {}
    results["M_B"] = fit_and_eval(train_df, test_df, "M_B (backlash only)", use_backlash=True)
    results["M_G"] = fit_and_eval(train_df, test_df, "M_G (generic only)", use_generic=True, generic_vars=generic_vars)
    results["M_S"] = fit_and_eval(train_df, test_df, "M_S (transmission state only)", use_state=True)
    results["M_BG"] = fit_and_eval(train_df, test_df, "M_BG (backlash+generic)", use_backlash=True, use_generic=True, generic_vars=generic_vars)
    results["M_BS"] = fit_and_eval(train_df, test_df, "M_BS (backlash+state)", use_backlash=True, use_state=True)
    results["M_all"] = fit_and_eval(train_df, test_df, "M_all (backlash+generic+state)", use_backlash=True, use_generic=True, use_state=True, generic_vars=generic_vars)

    print("\n--- 핵심 비교: paired bootstrap AUROC 차이 ---")
    for pair_name, (a, b) in [
        ("M_G - M_B    (generic이 static backlash보다 나은가 -- 핵심 비교)", ("M_G", "M_B")),
        ("M_S - M_B    (state가 static backlash보다 나은가 -- 핵심 비교)", ("M_S", "M_B")),
        ("M_all - M_B  (combined가 static backlash보다 나은가 -- primary comparison)", ("M_all", "M_B")),
        ("M_all - M_G   (state가 generic에 주는 추가가치)", ("M_all", "M_G")),
        ("M_all - M_BG  (state가 backlash+generic에 주는 추가가치)", ("M_all", "M_BG")),
        ("M_all - M_S   (backlash+generic이 state에 주는 추가가치)", ("M_all", "M_S")),
        ("M_all - M_BS  (generic이 backlash+state에 주는 추가가치)", ("M_all", "M_BS")),
        ("M_BG - M_G    (backlash가 generic에 주는 추가가치)", ("M_BG", "M_G")),
        ("M_BS - M_S    (backlash가 state에 주는 추가가치)", ("M_BS", "M_S")),
        ("M_S - M_G     (state vs generic 단독 비교)", ("M_S", "M_G")),
    ]:
        if results[a] is None or results[b] is None:
            continue
        mean_diff, ci_low, ci_high, n_valid = paired_bootstrap_auroc_diff(
            results[a]["pred"], results[b]["pred"], results[a]["y_test"]
        )
        sig = "유의(CI가 0을 안 포함)" if (ci_low > 0 or ci_high < 0) else "유의하지 않음(CI가 0 포함)"
        print(f"  {pair_name}: mean_diff={mean_diff:+.4f}, 95% CI=[{ci_low:+.4f}, {ci_high:+.4f}]  -> {sig}  (n_boot={n_valid})")

    # 리뷰 지적 반영(secondary robustness analysis, confirmatory protocol에는 없었음
    # -- 투명하게 별도 분석으로 표시): MB의 높은 AUROC가 "nominal vs degraded 구분"
    # 때문일 가능성을 배제하기 위해, 모델을 다시 fit하지 않고 이미 계산된 frozen
    # prediction을 backlash>0(degraded) subset으로만 슬라이싱해서 재평가.
    nonzero_mask = (test_df["backlash_rad"] > 0).values
    if nonzero_mask.sum() >= 10 and nonzero_mask.sum() < len(nonzero_mask):
        print(f"\n  --- [SECONDARY, non-confirmatory] Nominal(backlash=0) 제외, degraded subset(n={nonzero_mask.sum()})에서 frozen prediction 재평가 ---")
        print(f"  (모델을 다시 fit하지 않음 -- 이미 계산된 예측값을 subset만 골라 재평가하는 것)")
        for key in ["M_B", "M_G", "M_S", "M_all"]:
            if results[key] is None:
                continue
            y_sub = results[key]["y_test"][nonzero_mask]
            pred_sub = results[key]["pred"][nonzero_mask]
            if len(np.unique(y_sub)) > 1:
                auroc_sub = roc_auc_score(y_sub, pred_sub)
                print(f"    {key}: degraded-only AUROC={auroc_sub:.4f} (전체 AUROC={results[key]['auroc']:.4f})")
            else:
                print(f"    {key}: degraded subset이 단일 클래스라 AUROC 정의 안 됨")


if __name__ == "__main__":
    train_csv, test_csv, label = sys.argv[1], sys.argv[2], sys.argv[3]
    for prefix_k in (None, 50, 100, 200):
        run(train_csv, test_csv, label, prefix_k=prefix_k)
