from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SplitConfig:
    block_days: int = 7
    buffer_hours: int = 24
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42


def _assign_block_temporal_splits(
    timestamps: pd.Series, cfg: SplitConfig
) -> pd.Series:
    """
    Divide timeline into contiguous blocks across all seasons, interleave val/test
    evenly across the available blocks, and mark boundary buffer hours as 'buffer_drop'.
    """
    ts = pd.to_datetime(timestamps)
    t0 = ts.min()
    block_delta = pd.Timedelta(days=cfg.block_days)
    buffer_delta = pd.Timedelta(hours=cfg.buffer_hours)

    block_ids = ((ts - t0) // block_delta).astype(int)
    unique_blocks = sorted(block_ids.unique())
    n_blocks = len(unique_blocks)

    if n_blocks < 3:
        block_to_split = {b: "train" for b in unique_blocks}
    else:
        n_val = max(1, int(round(cfg.val_ratio * n_blocks)))
        n_test = max(1, int(round(cfg.test_ratio * n_blocks)))
        while n_val + n_test >= n_blocks:
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break

        k_non_train = n_val + n_test
        raw_positions = [
            int(round((i + 0.5) * n_blocks / k_non_train)) for i in range(k_non_train)
        ]
        positions: list[int] = []
        used: set[int] = set()
        for p in raw_positions:
            p = min(max(p, 0), n_blocks - 1)
            while p in used and p + 1 < n_blocks:
                p += 1
            while p in used and p - 1 >= 0:
                p -= 1
            used.add(p)
            positions.append(p)
        positions.sort()

        block_to_split = {b: "train" for b in unique_blocks}
        val_assigned = 0
        test_assigned = 0
        for pos in positions:
            b = unique_blocks[pos]
            val_need = (n_val - val_assigned) / max(n_val, 1)
            test_need = (n_test - test_assigned) / max(n_test, 1)
            if val_assigned < n_val and (test_assigned >= n_test or val_need >= test_need):
                block_to_split[b] = "val"
                val_assigned += 1
            else:
                block_to_split[b] = "test"
                test_assigned += 1

    raw_split = block_ids.map(block_to_split)

    # Drop timestamps within buffer_hours of any boundary where split labels change
    out_split = raw_split.copy()
    for b in unique_blocks:
        prev_split = block_to_split.get(b - 1)
        curr_split = block_to_split[b]
        if prev_split is not None and prev_split != curr_split:
            boundary = t0 + b * block_delta
            in_buffer = (ts >= boundary - buffer_delta / 2) & (ts < boundary + buffer_delta / 2)
            out_split.loc[in_buffer] = "buffer_drop"

    return out_split

def _assign_unseen_contingency_splits(
    init_branch_series: pd.Series, cfg: SplitConfig
) -> pd.Series:
    """Partition unique initiating contingency sets into disjoint train/val/test groups."""
    keys = [tuple(sorted(int(x) for x in lst)) for lst in init_branch_series]
    unique_keys = sorted(set(keys))

    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(unique_keys))

    n_total = len(unique_keys)
    n_train = int(round(cfg.train_ratio * n_total))
    n_val = int(round(cfg.val_ratio * n_total))

    key_to_split: dict[tuple[int, ...], str] = {}
    for rank, idx in enumerate(perm):
        k = unique_keys[int(idx)]
        if rank < n_train:
            key_to_split[k] = "train"
        elif rank < n_train + n_val:
            key_to_split[k] = "val"
        else:
            key_to_split[k] = "test"

    return pd.Series(
        [key_to_split[k] for k in keys],
        index=init_branch_series.index,
        dtype="object",
    )

def build_splits(sequences_df: pd.DataFrame, cfg: SplitConfig) -> pd.DataFrame:
    """Create leak-free temporal and unseen-contingency split assignments."""
    temporal = _assign_block_temporal_splits(sequences_df["timestamp"], cfg)
    contingency = _assign_unseen_contingency_splits(sequences_df["init_branch_ids"], cfg)

    combined = pd.Series("ignore", index=sequences_df.index, dtype="object")
    combined.loc[(temporal == "train") & (contingency == "train")] = "train"
    combined.loc[(temporal == "val") & (contingency == "val")] = "val"
    combined.loc[(temporal == "test") & (contingency == "test")] = "test"

    return pd.DataFrame(
        {
            "sample_id": sequences_df["sample_id"].astype(np.int64),
            "snapshot_id": sequences_df["snapshot_id"].astype(np.int64),
            "temporal_split": temporal.astype(str),
            "contingency_split": contingency.astype(str),
            "strict_combined_split": combined.astype(str),
        }
    )
