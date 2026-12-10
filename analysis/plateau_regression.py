"""
리뷰 지적(plateau-level regression) 반영.

각 task의 backlash>0 구간 평균 success rate(=plateau level)를 종속변수로,
그 task에서 관측된 평균 transmission-state feature(task-level summary,
예: 평균 reversal_rate, 평균 contact_ratio)를 독립변수로 삼아 회귀.

지금은 task가 3개뿐이라(SCENE3, SCENE4, LIVING_ROOM_SCENE2) formal한
p-value 기반 회귀는 자유도가 부족함 -- 대신 correlation과 산점도로
"task-level feature가 plateau level과 방향이 맞는지"를 정성적으로 보이는
것이 목표(discussion 섹션의 뒷받침 자료용, 강한 통계적 주장 아님).
"""
import sys
import numpy as np
import pandas as pd


def summarize_task(csv_path, task_name):
    df = pd.read_csv(csv_path)
    if "true_success" not in df.columns:
        print(f"경고: {csv_path}에 true_success 없음, 스킵")
        return None
    df = df.dropna(subset=["true_success"]).copy()
    df_deg = df[df["backlash_rad"] > 0]  # nominal 제외, degraded 구간만

    if len(df_deg) == 0:
        return None

    plateau_level = df_deg["true_success"].astype(int).mean()
    row = {
        "task": task_name,
        "n_episodes_degraded": len(df_deg),
        "plateau_level": plateau_level,
    }
    for col in ["mean_abs_relative_displacement", "reversal_rate", "contact_ratio", "mean_abs_transmitted_torque"]:
        if col in df_deg.columns:
            row[f"mean_{col}"] = df_deg[col].mean()
    return row


if __name__ == "__main__":
    # 사용법: python plateau_regression.py <csv1> <name1> <csv2> <name2> ...
    args = sys.argv[1:]
    pairs = list(zip(args[0::2], args[1::2]))

    rows = []
    for csv_path, task_name in pairs:
        row = summarize_task(csv_path, task_name)
        if row is not None:
            rows.append(row)

    if not rows:
        print("유효한 데이터 없음")
        sys.exit(1)

    result_df = pd.DataFrame(rows)
    print("\n" + "=" * 90)
    print("Task-level summary (plateau level vs task-level transmission-state feature)")
    print("=" * 90)
    print(result_df.to_string(index=False))

    print("\n--- Plateau level과의 상관계수 (task 수가 적어 참고용, 정식 검정 아님) ---")
    feature_cols = [c for c in result_df.columns if c.startswith("mean_") and c != "n_episodes_degraded"]
    for col in feature_cols:
        if col == "plateau_level":
            continue
        corr = result_df["plateau_level"].corr(result_df[col])
        print(f"  plateau_level vs {col}: r = {corr:.3f}")

    print("\n(주의: task가 3개뿐이라 상관계수는 매우 불안정함. 세 번째/네 번째 task가")
    print(" 추가되면 이 스크립트를 그대로 재사용해서 더 안정적인 회귀로 확장 가능.)")
