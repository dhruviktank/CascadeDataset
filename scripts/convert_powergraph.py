from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandapower as pp
import scipy.io as sio

from src.io_utils import apply_operating_point, build_base_ieee24, write_parquet


def _normalize_shape(arr: np.ndarray, path: Path, key: str) -> np.ndarray:
    """Normalize a 2D or 3D PowerGraph bus matrix into shape (N, 24, 4)."""
    if arr.ndim == 2:
        if arr.shape == (24, 4):
            return arr[None, :, :]
        if arr.shape == (4, 24):
            return arr.T[None, :, :]
    elif arr.ndim == 3:
        if arr.shape[1] == 24 and arr.shape[2] == 4:
            return arr
        if arr.shape[1] == 4 and arr.shape[2] == 24:
            return np.transpose(arr, (0, 2, 1))
        if arr.shape[0] == 24 and arr.shape[1] == 4:
            return np.transpose(arr, (2, 0, 1))
        if arr.shape[0] == 4 and arr.shape[1] == 24:
            return np.transpose(arr, (2, 1, 0))
    raise ValueError(f"Unexpected array shape {arr.shape} in {path} (key='{key}')")


def _load_mat_3d(path: str | Path, key: str | None = None) -> np.ndarray:
    """Load PowerGraph .mat (MATLAB v5/v7 or v7.3 HDF5, numeric or cell array) into (N, 24, 4)."""
    path = Path(path)
    try:
        mat = sio.loadmat(path, squeeze_me=False)
        data_keys = [k for k in mat.keys() if not k.startswith("__")]
        if not data_keys:
            raise ValueError(f"No data variables found in {path}")
        use_key = key or data_keys[0]
        raw = mat[use_key]

        if isinstance(raw, np.ndarray) and raw.dtype == object:
            cells = []
            for c in raw.reshape(-1):
                c_arr = np.asarray(c, dtype=np.float64)
                if c_arr.shape == (4, 24):
                    c_arr = c_arr.T
                cells.append(c_arr)
            arr = np.stack(cells, axis=0)
        else:
            arr = np.asarray(raw, dtype=np.float64)
    except NotImplementedError:
        import h5py  # Required only for MATLAB -v7.3 HDF5 files

        with h5py.File(path, "r") as f:
            data_keys = [k for k in f.keys() if not k.startswith("#")]
            if not data_keys:
                raise ValueError(f"No HDF5 datasets found in {path}")
            use_key = key or data_keys[0]
            raw = np.array(f[use_key])

            if raw.dtype == object:
                cells = []
                for ref in raw.reshape(-1):
                    c_arr = np.array(f[ref], dtype=np.float64)
                    if c_arr.shape == (4, 24):
                        c_arr = c_arr.T
                    cells.append(c_arr)
                arr = np.stack(cells, axis=0)
            else:
                arr = np.asarray(raw, dtype=np.float64)

    return _normalize_shape(arr, path, use_key)


def inspect_mat(path: str | Path, key: str | None = None) -> None:
    """Print variable keys, normalized shape, and per-column statistics."""
    path = Path(path)
    print(f"\n=== Inspecting {path} ===")
    try:
        mat = sio.loadmat(path, squeeze_me=False)
        keys = [k for k in mat.keys() if not k.startswith("__")]
        print(f"Keys (v5/v7): {keys}")
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as f:
            keys = [k for k in f.keys() if not k.startswith("#")]
            print(f"Keys (v7.3 HDF5): {keys}")

    arr = _load_mat_3d(path, key)
    print(f"Normalized shape (N, buses, features): {arr.shape}")
    for c in range(arr.shape[2]):
        col = arr[:, :, c]
        print(
            f"  col[{c}]: min={np.nanmin(col):10.4f}, max={np.nanmax(col):10.4f}, "
            f"mean={np.nanmean(col):10.4f}, nonzero_frac={np.mean(np.abs(col) > 1e-9):.3f}"
        )


def _allocate_bus_generation(
    target_pg_mw: float,
    min_p: np.ndarray,
    max_p: np.ndarray,
) -> np.ndarray:
    """Distribute total bus Pg across co-located generators within [min_p, max_p]."""
    total_min = float(np.sum(min_p))
    total_max = float(np.sum(max_p))
    clamped = float(np.clip(target_pg_mw, total_min, total_max))
    headroom = np.maximum(max_p - min_p, 0.0)
    total_headroom = float(np.sum(headroom))
    if total_headroom <= 1e-9:
        return min_p.copy()
    frac = (clamped - total_min) / total_headroom
    return min_p + frac * headroom


def convert_powergraph_opf(
    xopf_path: str | Path,
    yopf_path: str | Path,
    out_parquet: str | Path,
    xopf_key: str | None = None,
    yopf_key: str | None = None,
    start_timestamp: str = "2025-01-01 00:00:00",
    validate_samples: int = 20,
) -> None:
    net = build_base_ieee24()

    xopf = _load_mat_3d(xopf_path, xopf_key)
    yopf = _load_mat_3d(yopf_path, yopf_key)

    if xopf.shape != yopf.shape:
        raise ValueError(f"Shape mismatch: XOPF={xopf.shape}, YPOLAROPF={yopf.shape}")

    n_samples = xopf.shape[0]
    pd_mw = np.maximum(-xopf[:, :, 0], 0.0)
    qd_mvar = -xopf[:, :, 1]
    pg_mw = np.maximum(yopf[:, :, 0], 0.0)
    vm_pu = yopf[:, :, 2]
    va_deg = yopf[:, :, 3]

    load_buses = net.load["bus"].to_numpy(dtype=np.int32)

    gen_buses = net.gen["bus"].to_numpy(dtype=np.int32)
    gen_min = net.gen["min_p_mw"].to_numpy(dtype=np.float64)
    gen_max = net.gen["max_p_mw"].to_numpy(dtype=np.float64)

    sgen_buses = net.sgen["bus"].to_numpy(dtype=np.int32)
    sgen_min = net.sgen["min_p_mw"].to_numpy(dtype=np.float64)
    sgen_max = net.sgen["max_p_mw"].to_numpy(dtype=np.float64)

    eg_buses = net.ext_grid["bus"].to_numpy(dtype=np.int32)
    slack_bus_set = set(int(b) for b in eg_buses.tolist())
    eg_min_by_bus: dict[int, float] = {}
    eg_max_by_bus: dict[int, float] = {}
    for _, row in net.ext_grid.iterrows():
        b = int(row["bus"])
        mn = float(row["min_p_mw"]) if "min_p_mw" in row and pd.notna(row["min_p_mw"]) else 69.0
        mx = float(row["max_p_mw"]) if "max_p_mw" in row and pd.notna(row["max_p_mw"]) else 197.0
        eg_min_by_bus[b] = eg_min_by_bus.get(b, 0.0) + mn
        eg_max_by_bus[b] = eg_max_by_bus.get(b, 0.0) + mx

    all_gen_buses = sorted(set(gen_buses.tolist()) | set(sgen_buses.tolist()) | slack_bus_set)
    bus_to_gen_pos = {b: np.where(gen_buses == b)[0] for b in all_gen_buses}
    bus_to_sgen_pos = {b: np.where(sgen_buses == b)[0] for b in all_gen_buses}

    timestamps = pd.date_range(start_timestamp, periods=n_samples, freq="15min")
    rows: list[dict[str, Any]] = []

    for t in range(n_samples):
        lp = pd_mw[t, load_buses]
        lq = qd_mvar[t, load_buses]

        gp = np.zeros(len(net.gen), dtype=np.float64)
        sgp = np.zeros(len(net.sgen), dtype=np.float64)

        for b in all_gen_buses:
            g_pos = bus_to_gen_pos[b]
            sg_pos = bus_to_sgen_pos[b]
            target_pg = float(pg_mw[t, b])

            mins = np.concatenate([gen_min[g_pos], sgen_min[sg_pos]])
            maxs = np.concatenate([gen_max[g_pos], sgen_max[sg_pos]])
            if b in slack_bus_set:
                mins = np.append(mins, eg_min_by_bus[b])
                maxs = np.append(maxs, eg_max_by_bus[b])

            alloc = _allocate_bus_generation(target_pg, mins, maxs)
            n_g = len(g_pos)
            n_sg = len(sg_pos)
            if n_g > 0:
                gp[g_pos] = alloc[:n_g]
            if n_sg > 0:
                sgp[sg_pos] = alloc[n_g : n_g + n_sg]

        g_vm = vm_pu[t, gen_buses]
        eg_vm = vm_pu[t, eg_buses]

        rows.append(
            {
                "snapshot_id": int(t),
                "timestamp": timestamps[t],
                "load_p_mw": lp.astype(np.float32).tolist(),
                "load_q_mvar": lq.astype(np.float32).tolist(),
                "gen_p_mw": gp.astype(np.float32).tolist(),
                "sgen_p_mw": sgp.astype(np.float32).tolist(),
                "gen_vm_pu": g_vm.astype(np.float32).tolist(),
                "ext_grid_vm_pu": eg_vm.astype(np.float32).tolist(),
            }
        )

    out_df = pd.DataFrame(rows)
    write_parquet(out_df, out_parquet)
    print(f"Wrote {len(out_df):,} operating points -> {out_parquet}")

    if validate_samples > 0:
        check_ids = np.linspace(0, n_samples - 1, min(validate_samples, n_samples), dtype=int)
        converged = 0
        max_vm_err = 0.0
        max_va_err = 0.0
        worst_bus = -1
        for cid in check_ids:
            rec = rows[int(cid)]
            apply_operating_point(
                net,
                np.asarray(rec["load_p_mw"], dtype=np.float64),
                np.asarray(rec["load_q_mvar"], dtype=np.float64),
                np.asarray(rec["gen_p_mw"], dtype=np.float64),
                sgen_p_mw=np.asarray(rec["sgen_p_mw"], dtype=np.float64),
                gen_vm_pu=np.asarray(rec["gen_vm_pu"], dtype=np.float64),
                ext_grid_vm_pu=np.asarray(rec["ext_grid_vm_pu"], dtype=np.float64),
            )
            try:
                pp.runpp(net, algorithm="nr", enforce_q_lims=True)
                if net.converged:
                    converged += 1
                    res_bus = net.res_bus.sort_index()
                    vm_diffs = np.abs(res_bus["vm_pu"].to_numpy() - vm_pu[cid])
                    va_diffs = np.abs(res_bus["va_degree"].to_numpy() - va_deg[cid])
                    vm_err = float(np.max(vm_diffs))
                    va_err = float(np.max(va_diffs))
                    if vm_err > max_vm_err:
                        max_vm_err = vm_err
                        worst_bus = int(np.argmax(vm_diffs))
                    max_va_err = max(max_va_err, va_err)
            except Exception:
                pass

        print(
            f"Validation: {converged}/{len(check_ids)} converged | "
            f"max |Vm err| = {max_vm_err:.6f} p.u. (bus_id={worst_bus}) | "
            f"max |Va err| = {max_va_err:.4f} deg"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PowerGraph XOPF + YPOLAROPF .mat files into simulator input Parquet."
    )
    parser.add_argument("--xopf-mat", type=str, required=True, help="Path to XOPF .mat file")
    parser.add_argument("--yopf-mat", type=str, required=True, help="Path to YPOLAROPF .mat file")
    parser.add_argument("--xopf-key", type=str, default=None, help="Optional MATLAB variable name in XOPF")
    parser.add_argument("--yopf-key", type=str, default=None, help="Optional MATLAB variable name in YPOLAROPF")
    parser.add_argument(
        "--out",
        type=str,
        default="data/raw/ieee24_operating_points.parquet",
        help="Output Parquet path",
    )
    parser.add_argument(
        "--start-timestamp",
        type=str,
        default="2025-01-01 00:00:00",
        help="Start timestamp for 15-minute resolution index",
    )
    parser.add_argument(
        "--validate-samples",
        type=int,
        default=20,
        help="Number of snapshots to cross-check via AC-PF against YPOLAROPF (0 to skip)",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect .mat variable keys, shapes, and column stats, then exit",
    )
    args = parser.parse_args()

    if args.inspect:
        inspect_mat(args.xopf_mat, args.xopf_key)
        inspect_mat(args.yopf_mat, args.yopf_key)
        return

    convert_powergraph_opf(
        xopf_path=args.xopf_mat,
        yopf_path=args.yopf_mat,
        out_parquet=args.out,
        xopf_key=args.xopf_key,
        yopf_key=args.yopf_key,
        start_timestamp=args.start_timestamp,
        validate_samples=args.validate_samples,
    )


if __name__ == "__main__":
    main()
