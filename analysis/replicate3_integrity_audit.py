"""
리뷰 지적(데이터 무결성) 반영 -- Replicate3(final confirmatory test) manifest 검증.

"untouched replicate"라는 표현을 쓰려면:
  - severity별 표본 수가 계획과 일치
  - CSV 헤더 중복(race condition 오염) 없음
  - true_success 값이 전부 True/False bool로 정상 파싱됨
  - 결측 diagnostic row 없음
을 확인해야 함. 이 스크립트는 그 검증을 자동화.
"""
import sys
import pandas as pd


def audit(csv_path, expected_severities=(0.0, 0.01, 0.1, 1.0), expected_n_per_severity=40, tolerance=10):
    """
    expected_n_per_severity: 계획했던 값(예: --n-episodes 40).
    tolerance: n_envs로 나눠떨어지지 않으면 실제로는 계획보다 살짝 많이 도는 게
        정상 동작(예: n_envs=5, n_episodes=40 요청 시 실제로는 44개가 나올 수 있음
        -- 각 env가 최소 ceil(40/5)=8번은 돌아야 하는 벡터 환경 특성). 정확한 일치가
        아니라 이 허용 오차 범위 안인지로 판단.
    """
    print(f"\n{'='*70}\n{csv_path} 데이터 무결성 검증\n{'='*70}")

    with open(csv_path) as f:
        lines = f.readlines()
    header_count = sum(1 for l in lines if l.startswith("backlash_rad,"))
    print(f"  총 줄 수: {len(lines)}, 헤더 등장 횟수: {header_count}")
    if header_count != 1:
        print(f"  경고: 헤더가 {header_count}번 나타남 -- CSV 손상 의심, 이 파일은 'untouched'라고 부르면 안 됨")
        return False

    df = pd.read_csv(csv_path)

    if df["true_success"].dtype != bool:
        bad_values = df["true_success"].unique()
        print(f"  경고: true_success dtype이 bool이 아님({df['true_success'].dtype}), 값: {bad_values}")
        return False
    print(f"  true_success dtype: {df['true_success'].dtype} (정상)")

    print(f"  전체 episode 수: {len(df)}")

    print(f"\n  Severity별 표본 수:")
    all_ok = True
    for sev in expected_severities:
        n = (df["backlash_rad"] == sev).sum()
        diff = n - expected_n_per_severity
        status = "OK" if 0 <= diff <= tolerance else f"의심(계획={expected_n_per_severity}, 허용범위 초과)"
        if not (0 <= diff <= tolerance):
            all_ok = False
        print(f"    backlash={sev}: n={n} (계획 대비 +{diff})  [{status}]")

    unexpected_severities = set(df["backlash_rad"].unique()) - set(expected_severities)
    if unexpected_severities:
        print(f"  경고: 계획에 없던 severity 값 발견: {unexpected_severities}")
        all_ok = False

    key_cols = ["contact_ratio", "reversal_rate", "mean_abs_relative_displacement", "mean_abs_transmitted_torque"]
    missing = df[key_cols].isna().sum()
    if missing.sum() > 0:
        print(f"\n  경고: 결측치 발견:\n{missing[missing > 0]}")
        all_ok = False
    else:
        print(f"\n  결측치: 없음 (정상)")

    print(f"\n  {'>>> 이 파일은 무결성 검증을 통과, untouched replicate라고 부를 수 있음' if all_ok else '>>> 무결성 문제 있음, 재수집 필요'}")
    return all_ok


if __name__ == "__main__":
    for csv_path in sys.argv[1:]:
        audit(csv_path)
