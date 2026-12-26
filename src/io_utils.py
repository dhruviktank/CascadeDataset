from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pandapower as pp
import pyarrow as pa
import pyarrow.parquet as pq
from pandapower.pypower.idx_brch import BR_B, BR_R, BR_X, TAP
from pandapower.converter.pypower.to_ppc import to_ppc

ElemType = Literal["line", "trafo"]


@dataclass(frozen=True)
class BranchRecord:
    branch_id: int
    elem_type: ElemType
    pp_idx: int
    from_bus: int
    to_bus: int
    rate_a_mva: float
    r_pu: float = 0.0
    x_pu: float = 0.0
    b_pu: float = 0.0
    tap_ratio: float = 1.0


class BranchMap:
    """Bi-directional canonical mapping between unified branch IDs (0..37) and pandapower elements."""

    def __init__(self, records: list[BranchRecord]) -> None:
        self.records: list[BranchRecord] = sorted(records, key=lambda r: r.branch_id)
        self.by_id: dict[int, BranchRecord] = {r.branch_id: r for r in self.records}
        self.by_elem: dict[tuple[ElemType, int], int] = {
            (r.elem_type, r.pp_idx): r.branch_id for r in self.records
        }

    def __len__(self) -> int:
        return len(self.records)

    def to_branch_id(self, elem_type: ElemType, pp_idx: int) -> int:
        return self.by_elem[(elem_type, int(pp_idx))]

    def to_elem(self, branch_id: int) -> tuple[ElemType, int]:
        rec = self.by_id[int(branch_id)]
        return rec.elem_type, rec.pp_idx

    def all_ids(self) -> list[int]:
        return [r.branch_id for r in self.records]


def build_base_ieee24() -> pp.pandapowerNet:
    """
    Load IEEE 24-bus RTS and fix two pandapower case24_ieee_rts() discrepancies
    against MATPOWER System.m:
      1. Move transformer taps (1.03 / 1.02) from HV side to LV side (fbus = 3, 9, 10).
      2. Un-invert co-located sgen reactive bounds and aggregate onto gen / ext_grid.
    """
    net = pp.networks.case24_ieee_rts()

    # 1. Fix inverted transformer tap_side (System.m places taps on 138 kV LV fbus)
    if not net.trafo.empty:
        net.trafo["tap_side"] = "lv"

    # 2. Fix inverted sgen Q limits (min_q = -Qmax, max_q = -Qmin) and aggregate per bus
    if not net.sgen.empty and {"min_q_mvar", "max_q_mvar"}.issubset(net.sgen.columns):
        real_sgen_q_min = -net.sgen["max_q_mvar"].fillna(0.0)
        real_sgen_q_max = -net.sgen["min_q_mvar"].fillna(0.0)

        sgen_q_min_by_bus = real_sgen_q_min.groupby(net.sgen["bus"]).sum()
        sgen_q_max_by_bus = real_sgen_q_max.groupby(net.sgen["bus"]).sum()

        seen_gen_buses: set[int] = set()
        for idx, row in net.gen.iterrows():
            b = int(row["bus"])
            if b in sgen_q_min_by_bus.index and b not in seen_gen_buses:
                net.gen.loc[idx, "min_q_mvar"] = float(row["min_q_mvar"]) + float(
                    sgen_q_min_by_bus.loc[b]
                )
                net.gen.loc[idx, "max_q_mvar"] = float(row["max_q_mvar"]) + float(
                    sgen_q_max_by_bus.loc[b]
                )
                seen_gen_buses.add(b)

        seen_eg_buses: set[int] = set()
        for idx, row in net.ext_grid.iterrows():
            b = int(row["bus"])
            if b in sgen_q_min_by_bus.index and b not in seen_eg_buses:
                if "min_q_mvar" in net.ext_grid.columns and pd.notna(row["min_q_mvar"]):
                    net.ext_grid.loc[idx, "min_q_mvar"] = float(row["min_q_mvar"]) + float(
                        sgen_q_min_by_bus.loc[b]
                    )
                if "max_q_mvar" in net.ext_grid.columns and pd.notna(row["max_q_mvar"]):
                    net.ext_grid.loc[idx, "max_q_mvar"] = float(row["max_q_mvar"]) + float(
                        sgen_q_max_by_bus.loc[b]
                    )
                seen_eg_buses.add(b)

        net.sgen["min_q_mvar"] = 0.0
        net.sgen["max_q_mvar"] = 0.0

    return net


def fast_clone_net(net: pp.pandapowerNet) -> pp.pandapowerNet:
    """Fast pandapowerNet clone compatible with pandapower 2.x and 3.x."""
    data: dict[str, Any] = {}
    for key, val in net.items():
        if isinstance(val, pd.DataFrame):
            data[key] = val.copy(deep=True) if not val.empty else val.copy(deep=False)
        elif key == "_ppc":
            data[key] = None
        elif isinstance(val, dict):
            data[key] = val.copy()
        else:
            data[key] = val
    return pp.pandapowerNet(data)


def _extract_ppc_branch_params(
    net: pp.pandapowerNet,
) -> tuple[
    dict[int, tuple[float, float, float, float]],
    dict[int, tuple[float, float, float, float]],
]:
    """
    Convert a clean copy of `net` to PYPOWER/MATPOWER ppc (PI trafo model) and
    return per-element (r_pu, x_pu, b_pu, tap_ratio) dicts for lines and trafos.
    """
    work_net = fast_clone_net(net)
    if not work_net.line.empty:
        work_net.line["in_service"] = True
    if not work_net.trafo.empty:
        work_net.trafo["in_service"] = True

    ppc = to_ppc(
        work_net,
        calculate_voltage_angles=True,
        trafo_model="pi",
        init="flat",
        check_connectivity=False,
    )
    branch_arr = ppc["branch"]
    lookups = work_net.get("_pd2ppc_lookups") or {}
    branch_lookup = lookups.get("branch", {}) if isinstance(lookups, dict) else {}

    line_params: dict[int, tuple[float, float, float, float]] = {}
    if not work_net.line.empty:
        l_start = branch_lookup["line"][0] if "line" in branch_lookup else 0
        for offset, idx in enumerate(work_net.line.index):
            brow = branch_arr[l_start + offset]
            r_pu = float(np.real(brow[BR_R]))
            x_pu = float(np.real(brow[BR_X]))
            b_pu = float(np.real(brow[BR_B]))
            raw_tap = float(np.real(brow[TAP]))
            tap_ratio = 1.0 if abs(raw_tap) < 1e-12 else raw_tap
            line_params[int(idx)] = (r_pu, x_pu, b_pu, tap_ratio)

    trafo_params: dict[int, tuple[float, float, float, float]] = {}
    if not work_net.trafo.empty:
        t_start = branch_lookup["trafo"][0] if "trafo" in branch_lookup else len(work_net.line)
        for offset, idx in enumerate(work_net.trafo.index):
            brow = branch_arr[t_start + offset]
            r_pu = float(np.real(brow[BR_R]))
            x_pu = float(np.real(brow[BR_X]))
            b_pu = float(np.real(brow[BR_B]))
            raw_tap = float(np.real(brow[TAP]))
            tap_ratio = 1.0 if abs(raw_tap) < 1e-12 else raw_tap
            trafo_params[int(idx)] = (r_pu, x_pu, b_pu, tap_ratio)

    return line_params, trafo_params


def build_topology_map(net: pp.pandapowerNet) -> BranchMap:
    """Create canonical 0..N-1 branch IDs with static per-unit electrical parameters."""
    line_params, trafo_params = _extract_ppc_branch_params(net)
    records: list[BranchRecord] = []
    bid = 0

    for idx in sorted(net.line.index):
        row = net.line.loc[idx]
        vn_kv = float(net.bus.loc[int(row["from_bus"]), "vn_kv"])
        max_i_ka = float(row["max_i_ka"])
        rate_a_mva = float(np.sqrt(3.0) * vn_kv * max_i_ka)
        r_pu, x_pu, b_pu, tap_ratio = line_params[int(idx)]
        records.append(
            BranchRecord(
                branch_id=bid,
                elem_type="line",
                pp_idx=int(idx),
                from_bus=int(row["from_bus"]),
                to_bus=int(row["to_bus"]),
                rate_a_mva=round(rate_a_mva, 4),
                r_pu=round(r_pu, 8),
                x_pu=round(x_pu, 8),
                b_pu=round(b_pu, 8),
                tap_ratio=round(tap_ratio, 8),
            )
        )
        bid += 1

    for idx in sorted(net.trafo.index):
        row = net.trafo.loc[idx]
        r_pu, x_pu, b_pu, tap_ratio = trafo_params[int(idx)]
        records.append(
            BranchRecord(
                branch_id=bid,
                elem_type="trafo",
                pp_idx=int(idx),
                from_bus=int(row["hv_bus"]),
                to_bus=int(row["lv_bus"]),
                rate_a_mva=round(float(row["sn_mva"]), 4),
                r_pu=round(r_pu, 8),
                x_pu=round(x_pu, 8),
                b_pu=round(b_pu, 8),
                tap_ratio=round(tap_ratio, 8),
            )
        )
        bid += 1

    return BranchMap(records)


def save_topology(net: pp.pandapowerNet, branch_map: BranchMap, path: str | Path) -> None:
    payload = {
        "system": "case24_ieee_rts",
        "base_mva": float(net.sn_mva),
        "num_buses": int(len(net.bus)),
        "num_branches": len(branch_map),
        "num_lines": int(len(net.line)),
        "num_trafos": int(len(net.trafo)),
        "buses": [
            {
                "bus_id": int(idx),
                "vn_kv": float(net.bus.loc[idx, "vn_kv"]),
            }
            for idx in sorted(net.bus.index)
        ],
        "branches": [
            {
                "branch_id": r.branch_id,
                "elem_type": r.elem_type,
                "pp_idx": r.pp_idx,
                "from_bus": r.from_bus,
                "to_bus": r.to_bus,
                "rate_a_mva": r.rate_a_mva,
                "r_pu": r.r_pu,
                "x_pu": r.x_pu,
                "b_pu": r.b_pu,
                "tap_ratio": r.tap_ratio,
            }
            for r in branch_map.records
        ],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_topology(path: str | Path) -> BranchMap:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = [
        BranchRecord(
            branch_id=int(b["branch_id"]),
            elem_type=b["elem_type"],
            pp_idx=int(b["pp_idx"]),
            from_bus=int(b["from_bus"]),
            to_bus=int(b["to_bus"]),
            rate_a_mva=float(b["rate_a_mva"]),
            r_pu=float(b.get("r_pu", 0.0)),
            x_pu=float(b.get("x_pu", 0.0)),
            b_pu=float(b.get("b_pu", 0.0)),
            tap_ratio=float(b.get("tap_ratio", 1.0)),
        )
        for b in data["branches"]
    ]
    return BranchMap(records)


def apply_operating_point(
    net: pp.pandapowerNet,
    load_p_mw: np.ndarray,
    load_q_mvar: np.ndarray,
    gen_p_mw: np.ndarray,
    sgen_p_mw: np.ndarray | None = None,
    gen_vm_pu: np.ndarray | None = None,
    ext_grid_vm_pu: np.ndarray | None = None,
) -> None:
    """Write a single 15-minute operating point into the pandapower network in-place."""
    if len(load_p_mw) != len(net.load) or len(load_q_mvar) != len(net.load):
        raise ValueError(
            f"Expected {len(net.load)} loads, got p={len(load_p_mw)}, q={len(load_q_mvar)}"
        )
    if len(gen_p_mw) != len(net.gen):
        raise ValueError(f"Expected {len(net.gen)} gen entries, got {len(gen_p_mw)}")

    net.load["p_mw"] = np.asarray(load_p_mw, dtype=np.float64)
    net.load["q_mvar"] = np.asarray(load_q_mvar, dtype=np.float64)
    net.load["in_service"] = True

    net.gen["p_mw"] = np.asarray(gen_p_mw, dtype=np.float64)
    if gen_vm_pu is not None:
        if len(gen_vm_pu) != len(net.gen):
            raise ValueError(f"Expected {len(net.gen)} gen_vm_pu values, got {len(gen_vm_pu)}")
        net.gen["vm_pu"] = np.asarray(gen_vm_pu, dtype=np.float64)
    net.gen["in_service"] = True

    if not net.sgen.empty:
        if sgen_p_mw is not None:
            if len(sgen_p_mw) != len(net.sgen):
                raise ValueError(f"Expected {len(net.sgen)} sgen entries, got {len(sgen_p_mw)}")
            net.sgen["p_mw"] = np.asarray(sgen_p_mw, dtype=np.float64)
        net.sgen["in_service"] = True

    if ext_grid_vm_pu is not None:
        if len(ext_grid_vm_pu) != len(net.ext_grid):
            raise ValueError(
                f"Expected {len(net.ext_grid)} ext_grid_vm_pu values, got {len(ext_grid_vm_pu)}"
            )
        net.ext_grid["vm_pu"] = np.asarray(ext_grid_vm_pu, dtype=np.float64)

    net.line["in_service"] = True
    net.trafo["in_service"] = True


def extract_pre_contingency_state(
    net: pp.pandapowerNet,
    branch_map: BranchMap,
    snapshot_id: int,
    timestamp: pd.Timestamp,
) -> dict[str, Any]:
    """Extract canonical pre-contingency bus & branch features after converged base AC-PF."""
    bus_order = sorted(net.bus.index)

    branch_p_from: list[float] = []
    branch_q_from: list[float] = []
    branch_loading: list[float] = []

    for rec in branch_map.records:
        if rec.elem_type == "line":
            row = net.res_line.loc[rec.pp_idx]
            branch_p_from.append(float(row["p_from_mw"]))
            branch_q_from.append(float(row["q_from_mvar"]))
            branch_loading.append(float(row["loading_percent"]))
        else:
            row = net.res_trafo.loc[rec.pp_idx]
            branch_p_from.append(float(row["p_hv_mw"]))
            branch_q_from.append(float(row["q_hv_mvar"]))
            branch_loading.append(float(row["loading_percent"]))

    return {
        "snapshot_id": int(snapshot_id),
        "timestamp": pd.Timestamp(timestamp),
        "total_load_mw": float(net.load["p_mw"].sum()),
        "bus_vm_pu": net.res_bus.loc[bus_order, "vm_pu"].astype(np.float32).tolist(),
        "bus_va_deg": net.res_bus.loc[bus_order, "va_degree"].astype(np.float32).tolist(),
        "bus_p_mw": net.res_bus.loc[bus_order, "p_mw"].astype(np.float32).tolist(),
        "bus_q_mvar": net.res_bus.loc[bus_order, "q_mvar"].astype(np.float32).tolist(),
        "branch_p_from_mw": np.asarray(branch_p_from, dtype=np.float32).tolist(),
        "branch_q_from_mvar": np.asarray(branch_q_from, dtype=np.float32).tolist(),
        "branch_loading_pct": np.asarray(branch_loading, dtype=np.float32).tolist(),
    }


def load_operating_points(path: str | Path) -> pd.DataFrame:
    """Load raw 15-min operating points Parquet table."""
    df = pd.read_parquet(path)
    required = {"snapshot_id", "timestamp", "load_p_mw", "load_q_mvar", "gen_p_mw"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Operating points file missing columns: {sorted(missing)}")
    df = df.sort_values("snapshot_id").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def make_synthetic_operating_points(n_snapshots: int, seed: int = 42) -> pd.DataFrame:
    """Create realistic synthetic 15-min IEEE 24-bus operating points (including sgen)."""
    rng = np.random.default_rng(seed)
    base = build_base_ieee24()
    base_p = base.load["p_mw"].to_numpy(dtype=np.float64)
    base_q = base.load["q_mvar"].to_numpy(dtype=np.float64)
    base_gen = base.gen["p_mw"].to_numpy(dtype=np.float64)
    gen_max = base.gen["max_p_mw"].to_numpy(dtype=np.float64)
    gen_min = base.gen["min_p_mw"].to_numpy(dtype=np.float64)

    base_sgen = base.sgen["p_mw"].to_numpy(dtype=np.float64)
    sgen_max = base.sgen["max_p_mw"].to_numpy(dtype=np.float64)
    sgen_min = base.sgen["min_p_mw"].to_numpy(dtype=np.float64)

    timestamps = pd.date_range("2025-01-01 00:00:00", periods=n_snapshots, freq="15min")
    rows: list[dict[str, Any]] = []

    for i, ts in enumerate(timestamps):
        hour = ts.hour + ts.minute / 60.0
        day_of_year = ts.dayofyear
        diurnal = 0.85 + 0.14 * np.sin(2.0 * np.pi * (hour - 8.0) / 24.0)
        seasonal = 1.0 + 0.06 * np.cos(2.0 * np.pi * (day_of_year - 200.0) / 365.0)
        bus_noise = rng.normal(1.0, 0.03, size=len(base_p))
        scale = np.clip(diurnal * seasonal * bus_noise, 0.55, 1.08)

        lp = (base_p * scale).astype(np.float32)
        lq = (base_q * scale).astype(np.float32)

        total_scale = float(lp.sum() / max(base_p.sum(), 1e-6))
        gp = np.clip(base_gen * total_scale, gen_min, gen_max).astype(np.float32)
        sgp = np.clip(base_sgen * total_scale, sgen_min, sgen_max).astype(np.float32)

        rows.append(
            {
                "snapshot_id": i,
                "timestamp": ts,
                "load_p_mw": lp.tolist(),
                "load_q_mvar": lq.tolist(),
                "gen_p_mw": gp.tolist(),
                "sgen_p_mw": sgp.tolist(),
            }
        )

    return pd.DataFrame(rows)


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="zstd")
