from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import pandapower as pp

from src.io_utils import BranchMap
from src.simulator import SimConfig, simulate_cascade


@dataclass
class SamplerConfig:
    max_snapshots: int | None = 2000
    snapshot_strategy: Literal["all", "stratified_load", "uniform"] = "stratified_load"
    n_load_bins: int = 10
    run_n1: bool = True
    n2_per_snapshot: int = 50
    use_random_chemistry: bool = False
    rc_target_k: int = 2
    rc_sets_per_snapshot: int = 10
    seed: int = 42


def sample_snapshots(op_df: pd.DataFrame, cfg: SamplerConfig) -> pd.DataFrame:
    """Select representative snapshots preserving the annual load-duration distribution."""
    if cfg.snapshot_strategy == "all" or cfg.max_snapshots is None or cfg.max_snapshots >= len(op_df):
        return op_df.copy().reset_index(drop=True)

    rng = np.random.default_rng(cfg.seed)
    df = op_df.copy()

    if cfg.snapshot_strategy == "uniform":
        idx = np.sort(rng.choice(len(df), size=cfg.max_snapshots, replace=False))
        return df.iloc[idx].reset_index(drop=True)

    # Stratified across total active load quantile bins
    total_load = df["load_p_mw"].apply(lambda x: float(np.sum(x)))
    bins = pd.qcut(total_load, q=min(cfg.n_load_bins, len(df)), labels=False, duplicates="drop")
    df["_load_bin"] = bins

    selected_parts: list[pd.DataFrame] = []
    unique_bins = sorted(df["_load_bin"].unique())
    per_bin = cfg.max_snapshots // len(unique_bins)
    remainder = cfg.max_snapshots % len(unique_bins)

    for rank, b in enumerate(unique_bins):
        group = df[df["_load_bin"] == b]
        n_take = min(len(group), per_bin + (1 if rank < remainder else 0))
        chosen = rng.choice(group.index.to_numpy(), size=n_take, replace=False)
        selected_parts.append(df.loc[chosen])

    out = pd.concat(selected_parts, axis=0).drop(columns=["_load_bin"])
    return out.sort_values("snapshot_id").reset_index(drop=True)


def generate_static_contingencies(
    branch_map: BranchMap,
    snapshot_id: int,
    cfg: SamplerConfig,
) -> list[list[int]]:
    """Generate deterministic N-1 and N-2 initiating branch lists for a given snapshot."""
    all_ids = branch_map.all_ids()
    contingencies: list[list[int]] = []

    if cfg.run_n1:
        contingencies.extend([[bid] for bid in all_ids])

    if cfg.n2_per_snapshot > 0:
        all_pairs = [list(p) for p in itertools.combinations(all_ids, 2)]
        if cfg.n2_per_snapshot >= len(all_pairs):
            contingencies.extend(all_pairs)
        else:
            rng = np.random.default_rng(cfg.seed + int(snapshot_id) * 1009)
            chosen_idx = rng.choice(len(all_pairs), size=cfg.n2_per_snapshot, replace=False)
            for idx in sorted(chosen_idx):
                contingencies.append(all_pairs[int(idx)])

    return contingencies


def random_chemistry_search(
    converged_base_net: pp.pandapowerNet,
    branch_map: BranchMap,
    sim_cfg: SimConfig,
    target_k: int = 2,
    n_sets: int = 10,
    seed: int = 42,
    max_attempts: int = 200,
) -> list[list[int]]:
    """
    Random Chemistry (Rezaei et al., 2014) to find minimal malignant N-k branch sets
    that trigger secondary cascades or collapse without brute-force search.
    """
    rng = np.random.default_rng(seed)
    all_ids = branch_map.all_ids()
    n_branches = len(all_ids)
    found: set[tuple[int, ...]] = set()

    def is_malignant(branch_ids: list[int]) -> bool:
        res = simulate_cascade(converged_base_net, branch_ids, branch_map, sim_cfg)
        return len(res.events) > 0 or res.terminal_state != "STABLE"

    attempts = 0
    while len(found) < n_sets and attempts < max_attempts:
        attempts += 1
        # Step 1: Draw a large initial subset (half the grid) until it triggers a cascade
        subset = sorted(
            int(x) for x in rng.choice(all_ids, size=max(target_k * 4, n_branches // 3), replace=False)
        )
        if not is_malignant(subset):
            continue

        # Step 2: Iteratively halve subset while preserving malignancy
        while len(subset) > target_k * 2:
            half_size = max(target_k, len(subset) // 2)
            cand = sorted(int(x) for x in rng.choice(subset, size=half_size, replace=False))
            if is_malignant(cand):
                subset = cand
            else:
                break

        # Step 3: Prune down to exact target_k via combinations
        if len(subset) > target_k:
            combos = list(itertools.combinations(subset, target_k))
            rng.shuffle(combos)
            for combo in combos:
                cand_list = list(combo)
                if is_malignant(cand_list):
                    found.add(tuple(sorted(cand_list)))
                    break
        elif len(subset) == target_k:
            found.add(tuple(sorted(subset)))

    return [list(x) for x in sorted(found)]
