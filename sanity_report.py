from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _report_step_states(step_path: Path, seqs: pd.DataFrame) -> None:
    """Inspect optional step_states.parquet and print stage-level diagnostics."""
    print("\n--- Intermediate Stage States (step_states.parquet) ---")
    if not step_path.exists():
        print("  File not found (record_intermediate_states was false or no rows emitted).")
        return

    steps = pd.read_parquet(step_path)
    if steps.empty:
        print("  File exists but contains 0 rows.")
        return

    n_rows = len(steps)
    n_scenarios = int(steps["sample_id"].nunique())
    scenario_cov = 100.0 * n_scenarios / max(len(seqs), 1)
    stages_per_sample = steps.groupby("sample_id")["stage"].max()

    print(f"  Total stage rows            : {n_rows:,}")
    print(f"  Logged scenarios            : {n_scenarios:,} ({scenario_cov:5.2f}% of all scenarios)")
    print(
        f"  Max stage per scenario      : mean={stages_per_sample.mean():.2f}, "
        f"p95={np.quantile(stages_per_sample, 0.95):.1f}, max={int(stages_per_sample.max())}"
    )

    # Vectorized energized bus & in-service branch ratios
    bus_en = np.vstack([np.asarray(x, dtype=bool) for x in steps["bus_energized"]])
    bus_ratio = bus_en.mean(axis=1)

    br_in = np.vstack([np.asarray(x, dtype=bool) for x in steps["branch_in_service"]])
    br_ratio = br_in.mean(axis=1)

    print("\n  [Energized Bus & Online Branch Ratios]")
    print(
        f"    Bus energized ratio       : mean={bus_ratio.mean():.4f}, "
        f"p05={np.quantile(bus_ratio, 0.05):.4f}, p50={np.quantile(bus_ratio, 0.50):.4f}, "
        f"min={bus_ratio.min():.4f}"
    )
    print(
        f"    Full energized (100%)     : {int(np.sum(bus_ratio == 1.0)):>8,} "
        f"({100.0 * np.mean(bus_ratio == 1.0):5.2f}% of stage rows)"
    )
    print(
        f"    Partial blackout (0-100%) : {int(np.sum((bus_ratio > 0.0) & (bus_ratio < 1.0))):>8,} "
        f"({100.0 * np.mean((bus_ratio > 0.0) & (bus_ratio < 1.0)):5.2f}% of stage rows)"
    )
    print(
        f"    Total blackout (0%)       : {int(np.sum(bus_ratio == 0.0)):>8,} "
        f"({100.0 * np.mean(bus_ratio == 0.0):5.2f}% of stage rows)"
    )
    print(
        f"    Branch online ratio       : mean={br_ratio.mean():.4f}, min={br_ratio.min():.4f}"
    )

    # Stage-level collapse & trip breakdown
    collapsed = steps["stage_collapsed"].astype(bool).to_numpy()
    n_trips = steps["stage_trip_branch_ids"].apply(len).to_numpy(dtype=np.int64)
    collapsed_scenarios = int(steps.loc[collapsed, "sample_id"].nunique())

    print("\n  [Stage-Level Collapse & Trip Stats]")
    print(
        f"    Collapsed stage rows      : {int(collapsed.sum()):>8,} "
        f"({100.0 * collapsed.mean():5.2f}% of stage rows)"
    )
    print(
        f"    Scenarios with collapse   : {collapsed_scenarios:>8,} "
        f"({100.0 * collapsed_scenarios / max(n_scenarios, 1):5.2f}% of logged scenarios)"
    )

    stage_summary = pd.DataFrame(
        {
            "stage": steps["stage"].to_numpy(dtype=np.int64),
            "bus_ratio": bus_ratio,
            "collapsed": collapsed,
            "has_trip": n_trips > 0,
        }
    )

    print(f"\n    {'Stage':>5} | {'Rows':>8} | {'Avg Bus En.':>11} | {'Trip Rows':>9} | {'Collapse Rows':>13} | {'Collapse %':>10}")
    print("    " + "-" * 70)
    for stage_id, grp in stage_summary.groupby("stage"):
        cnt = len(grp)
        avg_en = float(grp["bus_ratio"].mean())
        trip_cnt = int(grp["has_trip"].sum())
        col_cnt = int(grp["collapsed"].sum())
        col_pct = 100.0 * col_cnt / max(cnt, 1)
        print(
            f"    {int(stage_id):>5} | {cnt:>8,} | {avg_en:>10.2%} | "
            f"{trip_cnt:>9,} | {col_cnt:>13,} | {col_pct:>9.2f}%"
        )

    # Cross-table consistency checks against sequences.parquet
    seq_indexed = seqs.set_index("sample_id")
    logged_ids = steps["sample_id"].unique()
    missing_ids = int(np.sum(~np.isin(logged_ids, seq_indexed.index.to_numpy())))

    logged_trip_sum = (
        pd.DataFrame({"sample_id": steps["sample_id"], "n_trips": n_trips})
        .groupby("sample_id")["n_trips"]
        .sum()
    )
    expected_len = seq_indexed.loc[logged_trip_sum.index, "cascade_length"]
    trip_mismatches = int((logged_trip_sum != expected_len).sum())

    collapsed_ids = steps.loc[collapsed, "sample_id"].unique()
    stable_collapse_conflicts = int(
        (seq_indexed.loc[collapsed_ids, "terminal_state"] == "STABLE").sum()
    )

    vm_vals = np.vstack([np.asarray(x, dtype=np.float64) for x in steps["bus_vm_pu"]])
    load_vals = np.vstack([np.asarray(x, dtype=np.float64) for x in steps["branch_loading_pct"]])
    non_finite = int((~np.isfinite(vm_vals)).sum() + (~np.isfinite(load_vals)).sum())

    print("\n  [Cross-Table Integrity Checks]")
    print(f"    Orphan sample_ids         : {missing_ids}")
    print(f"    Trip-count mismatches     : {trip_mismatches}")
    print(f"    STABLE + collapsed flags  : {stable_collapse_conflicts}")
    print(f"    Non-finite Vm/loading     : {non_finite}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect generated cascade dataset diagnostics.")
    parser.add_argument("--dir", type=str, required=True, help="Path to data/processed/<version>")
    args = parser.parse_args()

    out_dir = Path(args.dir)
    states = pd.read_parquet(out_dir / "states.parquet")
    seqs = pd.read_parquet(out_dir / "sequences.parquet")
    splits = pd.read_parquet(out_dir / "splits.parquet")
    audit = pd.read_parquet(out_dir / "audit.parquet")

    print("=" * 60)
    print(f"Dataset Sanity Report: {out_dir}")
    print("=" * 60)
    print(f"Valid pre-contingency snapshots : {len(states):,}")
    print(f"Total contingency scenarios     : {len(seqs):,}")
    print(f"Unique initiating sets          : {seqs['init_branch_ids'].apply(tuple).nunique():,}")

    print("\n--- Terminal State Breakdown ---")
    term_counts = seqs["terminal_state"].value_counts()
    for state, cnt in term_counts.items():
        print(f"  {state:<18} : {cnt:>8,} ({100.0 * cnt / len(seqs):5.2f}%)")

    print("\n--- Cascade Length Distribution (Secondary Trips) ---")
    len_counts = seqs["cascade_length"].value_counts().sort_index()
    for length, cnt in len_counts.items():
        print(f"  length = {length:<3}        : {cnt:>8,} ({100.0 * cnt / len(seqs):5.2f}%)")

    print("\n--- Solver Escalation Audit (Zero OPF Proxy) ---")
    total_pf = max(int(audit["pf_calls"].sum()), 1)
    for col in ["nr_auto_calls", "nr_flat_calls", "iwamoto_calls"]:
        val = int(audit[col].sum())
        print(f"  {col:<18} : {val:>10,} ({100.0 * val / total_pf:5.2f}% of PF calls)")

    print("\n--- Demand Not Served (DNS Ratio) Quantiles ---")
    dns = audit["dns_ratio"].to_numpy()
    for q in [0.50, 0.90, 0.95, 0.99, 1.00]:
        print(f"  p{int(q * 100):02d}                : {np.quantile(dns, q):.4f}")

    print("\n--- Split Counts ---")
    for col in ["temporal_split", "contingency_split", "strict_combined_split"]:
        print(f"  [{col}]")
        for k, v in splits[col].value_counts().items():
            print(f"    {k:<14} : {v:>8,} ({100.0 * v / len(splits):5.2f}%)")

    _report_step_states(out_dir / "step_states.parquet", seqs)


if __name__ == "__main__":
    main()
