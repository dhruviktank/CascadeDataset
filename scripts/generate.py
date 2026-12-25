from __future__ import annotations

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm

from src.io_utils import (
    BranchMap,
    apply_operating_point,
    build_base_ieee24,
    build_topology_map,
    extract_pre_contingency_state,
    load_operating_points,
    make_synthetic_operating_points,
    save_topology,
    write_parquet,
)
from src.sampler import (
    SamplerConfig,
    generate_static_contingencies,
    random_chemistry_search,
    sample_snapshots,
)
from src.simulator import SimConfig, simulate_cascade, validate_base_case
from src.splits import SplitConfig, build_splits


# Explicit PyArrow schemas prevent list<null> drift across chunks and cut disk/RAM usage
STATES_SCHEMA = pa.schema(
    [
        ("snapshot_id", pa.int64()),
        ("timestamp", pa.timestamp("ns")),
        ("total_load_mw", pa.float64()),
        ("bus_vm_pu", pa.list_(pa.float32())),
        ("bus_va_deg", pa.list_(pa.float32())),
        ("bus_p_mw", pa.list_(pa.float32())),
        ("bus_q_mvar", pa.list_(pa.float32())),
        ("branch_p_from_mw", pa.list_(pa.float32())),
        ("branch_q_from_mvar", pa.list_(pa.float32())),
        ("branch_loading_pct", pa.list_(pa.float32())),
    ]
)

SEQUENCES_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("snapshot_id", pa.int64()),
        ("timestamp", pa.timestamp("ns")),
        ("contingency_order", pa.int32()),
        ("init_branch_ids", pa.list_(pa.int32())),
        ("trip_branch_ids", pa.list_(pa.int32())),
        ("trip_stages", pa.list_(pa.int32())),
        ("cascade_length", pa.int32()),
        ("terminal_state", pa.string()),
    ]
)

AUDIT_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("snapshot_id", pa.int64()),
        ("pf_calls", pa.int32()),
        ("nr_auto_calls", pa.int32()),
        ("nr_flat_calls", pa.int32()),
        ("iwamoto_calls", pa.int32()),
        ("shed_tripped_mw", pa.float64()),
        ("shed_ufls_mw", pa.float64()),
        ("shed_uvls_mw", pa.float64()),
        ("shed_collapse_mw", pa.float64()),
        ("total_load_mw", pa.float64()),
        ("dns_ratio", pa.float64()),
        ("num_islands_final", pa.int32()),
    ]
)

STEP_STATES_SCHEMA = pa.schema(
    [
        ("sample_id", pa.int64()),
        ("snapshot_id", pa.int64()),
        ("stage", pa.int32()),
        ("bus_energized", pa.list_(pa.bool_())),
        ("bus_island_id", pa.list_(pa.int32())),
        ("bus_vm_pu", pa.list_(pa.float32())),
        ("bus_va_deg", pa.list_(pa.float32())),
        ("bus_p_mw", pa.list_(pa.float32())),
        ("bus_q_mvar", pa.list_(pa.float32())),
        ("branch_in_service", pa.list_(pa.bool_())),
        ("branch_p_from_mw", pa.list_(pa.float32())),
        ("branch_q_from_mvar", pa.list_(pa.float32())),
        ("branch_loading_pct", pa.list_(pa.float32())),
        ("stage_trip_branch_ids", pa.list_(pa.int32())),
        ("stage_collapsed", pa.bool_()),
    ]
)


class _ChunkedParquetWriter:
    """Lazily opens a zstd-compressed ParquetWriter and appends schema-validated row groups."""

    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self.path = path
        self.schema = schema
        self._writer: pq.ParquetWriter | None = None
        self.rows_written: int = 0

    def write_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
        df = pd.DataFrame(rows)
        table = pa.Table.from_pandas(df, schema=self.schema, preserve_index=False)
        self._writer.write_table(table)
        self.rows_written += len(rows)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


# Per-worker cached objects (initialized once per process)
_WORKER_NET = None
_WORKER_BMAP: BranchMap | None = None
_WORKER_CFG: dict[str, Any] | None = None


def _init_worker(cfg: dict[str, Any]) -> None:
    global _WORKER_NET, _WORKER_BMAP, _WORKER_CFG
    _WORKER_NET = build_base_ieee24()
    _WORKER_BMAP = build_topology_map(_WORKER_NET)
    _WORKER_CFG = cfg


def _process_snapshot(
    row: dict[str, Any],
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[list[dict[str, Any]]],
]:
    """Validate one operating point and simulate all assigned contingencies in deterministic order."""
    assert _WORKER_NET is not None and _WORKER_BMAP is not None and _WORKER_CFG is not None

    base_filter = _WORKER_CFG["base_case_filter"]
    sim_kwargs = {
        k: v for k, v in _WORKER_CFG["simulator"].items() if k != "log_no_cascade_steps"
    }
    sim_cfg = SimConfig(**sim_kwargs)
    log_no_cascade = bool(_WORKER_CFG["simulator"].get("log_no_cascade_steps", False))
    samp_cfg = SamplerConfig(
        seed=_WORKER_CFG["seed"],
        **_WORKER_CFG["sampling"],
    )

    snapshot_id = int(row["snapshot_id"])
    timestamp = pd.Timestamp(row["timestamp"])

    raw_sgen_p = row.get("sgen_p_mw")
    raw_gen_vm = row.get("gen_vm_pu")
    raw_eg_vm = row.get("ext_grid_vm_pu")

    apply_operating_point(
        _WORKER_NET,
        np.asarray(row["load_p_mw"], dtype=np.float64),
        np.asarray(row["load_q_mvar"], dtype=np.float64),
        np.asarray(row["gen_p_mw"], dtype=np.float64),
        sgen_p_mw=np.asarray(raw_sgen_p, dtype=np.float64) if raw_sgen_p is not None else None,
        gen_vm_pu=np.asarray(raw_gen_vm, dtype=np.float64) if raw_gen_vm is not None else None,
        ext_grid_vm_pu=np.asarray(raw_eg_vm, dtype=np.float64) if raw_eg_vm is not None else None,
    )


    is_valid = validate_base_case(
        _WORKER_NET,
        v_min_pu=float(base_filter["v_min_pu"]),
        v_max_pu=float(base_filter["v_max_pu"]),
        max_pre_loading_pct=float(base_filter["max_pre_loading_pct"]),
    )
    if not is_valid:
        return None, [], [], []

    state_record = extract_pre_contingency_state(
        _WORKER_NET, _WORKER_BMAP, snapshot_id=snapshot_id, timestamp=timestamp
    )

    contingencies = generate_static_contingencies(_WORKER_BMAP, snapshot_id, samp_cfg)
    if samp_cfg.use_random_chemistry:
        rc_sim_cfg = replace(sim_cfg, record_intermediate_states=False)
        rc_sets = random_chemistry_search(
            _WORKER_NET,
            _WORKER_BMAP,
            rc_sim_cfg,
            target_k=samp_cfg.rc_target_k,
            n_sets=samp_cfg.rc_sets_per_snapshot,
            seed=samp_cfg.seed + snapshot_id * 31,
        )
        seen = {tuple(sorted(int(b) for b in c)) for c in contingencies}
        for c in rc_sets:
            key = tuple(sorted(int(b) for b in c))
            if key not in seen:
                contingencies.append(list(key))
                seen.add(key)

    # Sort within snapshot by (contingency_order, init_branch_ids) for globally deterministic sample_ids
    contingencies = [sorted(int(b) for b in c) for c in contingencies]
    contingencies.sort(key=lambda c: (len(c), tuple(c)))

    seq_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    scenario_steps: list[list[dict[str, Any]]] = []

    for init_ids in contingencies:
        res = simulate_cascade(_WORKER_NET, init_ids, _WORKER_BMAP, sim_cfg)
        trip_ids = [int(e.branch_id) for e in res.events]
        trip_stages = [int(e.stage) for e in res.events]

        total_shed = (
            res.shed_tripped_mw
            + res.shed_ufls_mw
            + res.shed_uvls_mw
            + res.shed_collapse_mw
        )
        dns_ratio = float(total_shed / res.total_load_mw) if res.total_load_mw > 1e-6 else 0.0

        seq_rows.append(
            {
                "snapshot_id": snapshot_id,
                "timestamp": timestamp,
                "contingency_order": int(len(res.init_branch_ids)),
                "init_branch_ids": res.init_branch_ids,
                "trip_branch_ids": trip_ids,
                "trip_stages": trip_stages,
                "cascade_length": int(len(trip_ids)),
                "terminal_state": res.terminal_state,
            }
        )
        audit_rows.append(
            {
                "snapshot_id": snapshot_id,
                "pf_calls": int(res.pf_calls),
                "nr_auto_calls": int(res.nr_auto_calls),
                "nr_flat_calls": int(res.nr_flat_calls),
                "iwamoto_calls": int(res.iwamoto_calls),
                "shed_tripped_mw": float(res.shed_tripped_mw),
                "shed_ufls_mw": float(res.shed_ufls_mw),
                "shed_uvls_mw": float(res.shed_uvls_mw),
                "shed_collapse_mw": float(res.shed_collapse_mw),
                "total_load_mw": float(res.total_load_mw),
                "dns_ratio": dns_ratio,
                "num_islands_final": int(res.num_islands_final),
            }
        )

        step_dicts: list[dict[str, Any]] = []
        if sim_cfg.record_intermediate_states and (
            log_no_cascade or len(res.events) > 0 or res.terminal_state != "STABLE"
        ):
            for st in res.stage_states:
                step_dicts.append(
                    {
                        "snapshot_id": snapshot_id,
                        "stage": int(st.stage),
                        "bus_energized": st.bus_energized,
                        "bus_island_id": st.bus_island_id,
                        "bus_vm_pu": st.bus_vm_pu,
                        "bus_va_deg": st.bus_va_deg,
                        "bus_p_mw": st.bus_p_mw,
                        "bus_q_mvar": st.bus_q_mvar,
                        "branch_in_service": st.branch_in_service,
                        "branch_p_from_mw": st.branch_p_from_mw,
                        "branch_q_from_mvar": st.branch_q_from_mvar,
                        "branch_loading_pct": st.branch_loading_pct,
                        "stage_trip_branch_ids": st.stage_trip_branch_ids,
                        "stage_collapsed": bool(st.stage_collapsed),
                    }
                )
        scenario_steps.append(step_dicts)

    return state_record, seq_rows, audit_rows, scenario_steps


def _flush_chunk(
    chunk_results: list[
        tuple[
            dict[str, Any] | None,
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[list[dict[str, Any]]],
        ]
    ],
    next_sample_id: int,
    states_writer: _ChunkedParquetWriter,
    seq_writer: _ChunkedParquetWriter,
    audit_writer: _ChunkedParquetWriter,
    step_writer: _ChunkedParquetWriter | None,
) -> tuple[int, int]:
    """Assign deterministic sample_ids to one ordered chunk and flush to Parquet row groups."""
    state_chunk: list[dict[str, Any]] = []
    seq_chunk: list[dict[str, Any]] = []
    audit_chunk: list[dict[str, Any]] = []
    step_chunk: list[dict[str, Any]] = []
    dropped = 0

    for st, seqs, audits, steps_list in chunk_results:
        if st is None:
            dropped += 1
            continue
        state_chunk.append(st)
        for seq_row, audit_row, step_rows in zip(seqs, audits, steps_list):
            sid = next_sample_id
            next_sample_id += 1
            seq_row["sample_id"] = sid
            audit_row["sample_id"] = sid
            seq_chunk.append(seq_row)
            audit_chunk.append(audit_row)

            if step_writer is not None and step_rows:
                for step_row in step_rows:
                    step_row["sample_id"] = sid
                    step_chunk.append(step_row)

    states_writer.write_rows(state_chunk)
    seq_writer.write_rows(seq_chunk)
    audit_writer.write_rows(audit_chunk)
    if step_writer is not None:
        step_writer.write_rows(step_chunk)

    return next_sample_id, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEE 24-bus cascade sequence dataset.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--synthetic-demo",
        type=int,
        default=0,
        help="If greater than 0, generate N synthetic snapshots instead of reading raw parquet",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["paths"]["output_dir"]) / cfg["dataset_version"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save frozen canonical topology
    base_net = build_base_ieee24()
    branch_map = build_topology_map(base_net)
    save_topology(base_net, branch_map, out_dir / "topology.json")

    # Load or synthesize operating points
    if args.synthetic_demo > 0:
        op_df = make_synthetic_operating_points(args.synthetic_demo, seed=cfg["seed"])
    else:
        op_df = load_operating_points(cfg["paths"]["raw_operating_points"])

    samp_cfg = SamplerConfig(seed=cfg["seed"], **cfg["sampling"])
    selected_df = (
        sample_snapshots(op_df, samp_cfg).sort_values("snapshot_id").reset_index(drop=True)
    )
    del op_df
    gc.collect()

    n_snapshots = len(selected_df)
    num_workers = int(cfg["execution"]["num_workers"])
    chunk_size = max(1, int(cfg["execution"].get("chunk_size", 500)))
    record_steps = bool(cfg["simulator"].get("record_intermediate_states", False))

    states_path = out_dir / "states.parquet"
    seq_path = out_dir / "sequences.parquet"
    audit_path = out_dir / "audit.parquet"
    step_path = out_dir / "step_states.parquet"

    # Remove stale step_states.parquet if regenerating with record_intermediate_states=false
    if step_path.exists():
        step_path.unlink()

    states_writer = _ChunkedParquetWriter(states_path, STATES_SCHEMA)
    seq_writer = _ChunkedParquetWriter(seq_path, SEQUENCES_SCHEMA)
    audit_writer = _ChunkedParquetWriter(audit_path, AUDIT_SCHEMA)
    step_writer = _ChunkedParquetWriter(step_path, STEP_STATES_SCHEMA) if record_steps else None

    next_sample_id = 0
    dropped_base_cases = 0

    try:
        with tqdm(total=n_snapshots, desc="Simulating snapshots") as pbar:
            if num_workers <= 1:
                _init_worker(cfg)
                for start in range(0, n_snapshots, chunk_size):
                    chunk_records = selected_df.iloc[start : start + chunk_size].to_dict(
                        orient="records"
                    )
                    chunk_results = []
                    for rec in chunk_records:
                        chunk_results.append(_process_snapshot(rec))
                        pbar.update(1)

                    next_sample_id, dropped = _flush_chunk(
                        chunk_results,
                        next_sample_id,
                        states_writer,
                        seq_writer,
                        audit_writer,
                        step_writer,
                    )
                    dropped_base_cases += dropped
                    del chunk_records, chunk_results
                    gc.collect()
            else:
                # Single worker pool stays warm across all chunks
                with ProcessPoolExecutor(
                    max_workers=num_workers, initializer=_init_worker, initargs=(cfg,)
                ) as ex:
                    for start in range(0, n_snapshots, chunk_size):
                        chunk_records = selected_df.iloc[start : start + chunk_size].to_dict(
                            orient="records"
                        )
                        future_to_pos = {
                            ex.submit(_process_snapshot, rec): pos
                            for pos, rec in enumerate(chunk_records)
                        }
                        chunk_results: list[Any] = [None] * len(chunk_records)
                        for fut in as_completed(future_to_pos):
                            pos = future_to_pos[fut]
                            chunk_results[pos] = fut.result()
                            pbar.update(1)

                        next_sample_id, dropped = _flush_chunk(
                            chunk_results,
                            next_sample_id,
                            states_writer,
                            seq_writer,
                            audit_writer,
                            step_writer,
                        )
                        dropped_base_cases += dropped
                        del chunk_records, future_to_pos, chunk_results
                        gc.collect()
    finally:
        states_writer.close()
        seq_writer.close()
        audit_writer.close()
        if step_writer is not None:
            step_writer.close()

    if seq_writer.rows_written == 0:
        raise RuntimeError(
            "No valid base cases converged. Check operating point scaling or filter limits."
        )

    # Build leak-free splits from just the 4 lightweight index columns of sequences.parquet
    split_cols = ["sample_id", "snapshot_id", "timestamp", "init_branch_ids"]
    seq_meta = pd.read_parquet(seq_path, columns=split_cols)
    split_cfg = SplitConfig(seed=cfg["seed"], **cfg["splits"])
    splits_df = build_splits(seq_meta, split_cfg)
    write_parquet(splits_df, out_dir / "splits.parquet")

    num_step_rows = step_writer.rows_written if step_writer is not None else 0
    print(
        f"Done -> {out_dir} | Valid snapshots: {states_writer.rows_written}/{n_snapshots} "
        f"(dropped {dropped_base_cases}) | Total scenarios: {seq_writer.rows_written:,} "
        f"| Step state rows: {num_step_rows:,}"
    )


if __name__ == "__main__":
    main()
