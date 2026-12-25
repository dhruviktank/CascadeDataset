from __future__ import annotations

import pandas as pd

from src.io_utils import build_base_ieee24, build_topology_map
from src.simulator import SimConfig, simulate_cascade, validate_base_case
from src.splits import SplitConfig, build_splits


def test_topology_covers_all_ieee24_branches() -> None:
    net = build_base_ieee24()
    bmap = build_topology_map(net)
    assert len(bmap) == len(net.line) + len(net.trafo) == 38
    assert bmap.all_ids() == list(range(38))


def test_base_case_converges_cleanly() -> None:
    net = build_base_ieee24()
    assert validate_base_case(net, v_min_pu=0.90, v_max_pu=1.10, max_pre_loading_pct=100.0)


def test_simulation_is_deterministic() -> None:
    net = build_base_ieee24()
    assert validate_base_case(net, v_min_pu=0.90, v_max_pu=1.10, max_pre_loading_pct=100.0)
    bmap = build_topology_map(net)
    cfg = SimConfig()

    # Run identical N-2 outage twice and confirm bit-exact sequence & audit equality
    res1 = simulate_cascade(net, [0, 5], bmap, cfg)
    res2 = simulate_cascade(net, [5, 0], bmap, cfg)

    assert res1.init_branch_ids == res2.init_branch_ids == [0, 5]
    assert [e.branch_id for e in res1.events] == [e.branch_id for e in res2.events]
    assert [e.stage for e in res1.events] == [e.stage for e in res2.events]
    assert res1.terminal_state == res2.terminal_state
    assert res1.pf_calls == res2.pf_calls
    assert res1.shed_ufls_mw == res2.shed_ufls_mw
    assert res1.shed_collapse_mw == res2.shed_collapse_mw


def test_temporal_split_enforces_buffer_gap() -> None:
    # 60 days of hourly timestamps with 24-hour buffer
    ts = pd.date_range("2025-01-01", periods=60 * 24, freq="1h")
    df = pd.DataFrame(
        {
            "sample_id": range(len(ts)),
            "snapshot_id": range(len(ts)),
            "timestamp": ts,
            "init_branch_ids": [[i % 38] for i in range(len(ts))],
        }
    )
    cfg = SplitConfig(block_days=7, buffer_hours=24)
    splits = build_splits(df, cfg)
    merged = df.merge(splits, on=["sample_id", "snapshot_id"])

    train_ts = merged.loc[merged["temporal_split"] == "train", "timestamp"].to_numpy()
    test_ts = merged.loc[merged["temporal_split"] == "test", "timestamp"].to_numpy()

    assert len(train_ts) > 0 and len(test_ts) > 0
    min_gap_hours = min(
        abs(int((t1 - t2) / pd.Timedelta(hours=1)))
        for t1 in test_ts[:50]
        for t2 in train_ts
    )
    assert min_gap_hours >= 24
