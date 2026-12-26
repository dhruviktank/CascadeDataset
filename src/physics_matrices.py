from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PhysicsMatrices:
    """Exact static or stage-conditioned DC/AC network sensitivity and distance matrices."""

    num_buses: int
    num_branches: int
    base_mva: float
    slack_bus: int
    from_bus: np.ndarray            # (L,) int64
    to_bus: np.ndarray              # (L,) int64
    in_service: np.ndarray          # (L,) bool
    b_series: np.ndarray            # (L,) float64: DC susceptance 1 / (x_pu * tap_ratio)
    B_f: np.ndarray                 # (L, N) float64: branch susceptance matrix
    B_bus: np.ndarray               # (N, N) float64: nodal DC susceptance matrix
    Y_bus: np.ndarray               # (N, N) complex128: branch AC nodal admittance matrix
    ptdf: np.ndarray                # (L, N) float64: DC Power Transfer Distribution Factors
    lodf: np.ndarray                # (L, L) float64: DC Line Outage Distribution Factors
    is_bridge: np.ndarray           # (L,) bool: True for active cut-edges (radial lines)
    elec_dist_dc: np.ndarray        # (N, N) float64: DC Thevenin reactance distance (p.u.)
    elec_dist_ac: np.ndarray        # (N, N) float64: AC Thevenin |Z_th| distance (p.u.)
    branch_elec_dist_dc: np.ndarray # (L, L) float64: branch-to-branch DC distance (p.u.)


def load_topology_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _connected_components(
    num_buses: int,
    from_bus: np.ndarray,
    to_bus: np.ndarray,
    active: np.ndarray,
) -> list[list[int]]:
    """Return sorted connected components of buses over active branches."""
    adj: list[list[int]] = [[] for _ in range(num_buses)]
    for ok, u, v in zip(active, from_bus, to_bus):
        if ok:
            ui, vi = int(u), int(v)
            adj[ui].append(vi)
            adj[vi].append(ui)

    visited = [False] * num_buses
    comps: list[list[int]] = []
    for start in range(num_buses):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            comp.append(node)
            for nb in adj[node]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comp.sort()
        comps.append(comp)
    comps.sort(key=lambda c: c[0])
    return comps


def compute_physics_matrices(
    topology: str | Path | dict[str, Any],
    slack_bus: int = 12,
    in_service: np.ndarray | list[bool] | None = None,
    bridge_tol: float = 1e-6,
) -> PhysicsMatrices:
    """
    Build exact MATPOWER-equivalent DC PTDF, LODF, AC Y_bus, and Thevenin electrical
    distance matrices directly from topology.json.

    Parameters
    ----------
    topology : str | Path | dict
        Path to topology.json or already-loaded dictionary.
    slack_bus : int
        0-indexed reference bus ID (default 12 = MATPOWER Bus 13 for IEEE 24-bus).
        LODF and electrical distances are invariant to slack_bus choice.
    in_service : array-like of bool, optional
        Length-L mask of online branches (use stage-t branch_in_service during cascades).
        If None, all branches are online.
    bridge_tol : float
        Threshold on (1 - PTDF_self) below which an active branch is flagged as a bridge.
    """
    topo = load_topology_json(topology) if not isinstance(topology, dict) else topology
    branches = sorted(topo["branches"], key=lambda b: int(b["branch_id"]))

    n_buses = int(topo["num_buses"])
    n_branches = len(branches)
    base_mva = float(topo.get("base_mva", 100.0))

    from_bus = np.array([int(b["from_bus"]) for b in branches], dtype=np.int64)
    to_bus = np.array([int(b["to_bus"]) for b in branches], dtype=np.int64)
    r_pu = np.array([float(b["r_pu"]) for b in branches], dtype=np.float64)
    x_pu = np.array([float(b["x_pu"]) for b in branches], dtype=np.float64)
    b_pu = np.array([float(b["b_pu"]) for b in branches], dtype=np.float64)
    tap = np.array([float(b.get("tap_ratio", 1.0)) for b in branches], dtype=np.float64)
    tap = np.where(np.abs(tap) < 1e-12, 1.0, tap)

    if in_service is None:
        active = np.ones(n_branches, dtype=bool)
    else:
        active = np.asarray(in_service, dtype=bool)
        if active.shape != (n_branches,):
            raise ValueError(f"Expected in_service shape ({n_branches},), got {active.shape}")

    # 1. Exact MATPOWER makeBdc formulation: b_k = 1 / (x_k * tap_k)
    #    Invariant to HV/LV transformer orientation stored in topology.json.
    b_series = np.where(active, 1.0 / (x_pu * tap), 0.0)

    C_f = np.zeros((n_branches, n_buses), dtype=np.float64)
    active_idx = np.where(active)[0]
    C_f[active_idx, from_bus[active_idx]] = 1.0
    C_f[active_idx, to_bus[active_idx]] = -1.0

    B_f = b_series[:, None] * C_f
    B_bus = C_f.T @ B_f

    # 2. Exact branch AC Y_bus (PI model with tap on from_bus; excludes bus shunt reactors)
    Y_bus = np.zeros((n_buses, n_buses), dtype=np.complex128)
    for k in active_idx:
        f, t = int(from_bus[k]), int(to_bus[k])
        y_s = 1.0 / complex(r_pu[k], x_pu[k])
        y_sh = complex(0.0, 0.5 * b_pu[k])
        a = tap[k]
        Y_bus[f, f] += (y_s + y_sh) / (a * a)
        Y_bus[t, t] += y_s + y_sh
        Y_bus[f, t] -= y_s / a
        Y_bus[t, f] -= y_s / a

    # 3. Component-wise PTDF and DC/AC Thevenin electrical distances (handles islanding safely)
    comps = _connected_components(n_buses, from_bus, to_bus, active)
    ptdf = np.zeros((n_branches, n_buses), dtype=np.float64)

    elec_dist_dc = np.full((n_buses, n_buses), np.inf, dtype=np.float64)
    np.fill_diagonal(elec_dist_dc, 0.0)

    elec_dist_ac = np.full((n_buses, n_buses), np.inf, dtype=np.float64)
    np.fill_diagonal(elec_dist_ac, 0.0)

    for comp in comps:
        if len(comp) <= 1:
            continue

        comp_set = set(comp)
        comp_branches = np.array(
            [k for k in active_idx if int(from_bus[k]) in comp_set and int(to_bus[k]) in comp_set],
            dtype=np.int64,
        )

        # PTDF for this island using slack_bus if present, else lowest bus_id
        ref = slack_bus if slack_bus in comp_set else comp[0]
        non_ref = [b for b in comp if b != ref]
        if len(comp_branches) > 0 and len(non_ref) > 0:
            B_red = B_bus[np.ix_(non_ref, non_ref)]
            Bf_sub = B_f[np.ix_(comp_branches, non_ref)]
            # Solve B_red * H^T = Bf_sub^T -> H = Bf_sub * B_red^{-1}
            ptdf_sub = np.linalg.solve(B_red, Bf_sub.T).T
            ptdf[np.ix_(comp_branches, non_ref)] = ptdf_sub

        # DC Thevenin / Klein resistance distance: D_dc(i, j) = X_ii + X_jj - 2 * X_ij
        B_sub = B_bus[np.ix_(comp, comp)]
        X_sub = np.linalg.pinv(B_sub, rcond=1e-12)
        x_diag = np.diag(X_sub)
        D_dc = np.maximum(x_diag[:, None] + x_diag[None, :] - 2.0 * X_sub, 0.0)
        np.fill_diagonal(D_dc, 0.0)
        elec_dist_dc[np.ix_(comp, comp)] = D_dc

        # AC Thevenin impedance magnitude distance: |Z_ii + Z_jj - 2 * Z_ij|
        Y_sub = Y_bus[np.ix_(comp, comp)]
        Z_sub = np.linalg.pinv(Y_sub, rcond=1e-12)
        z_diag = np.diag(Z_sub)
        D_ac = np.abs(z_diag[:, None] + z_diag[None, :] - 2.0 * Z_sub)
        np.fill_diagonal(D_ac, 0.0)
        elec_dist_ac[np.ix_(comp, comp)] = D_ac

    # 4. Exact DC LODF with explicit bridge protection
    #    H_f[l, k] = PTDF[l, f_k] - PTDF[l, t_k]
    H_f = ptdf @ C_f.T
    self_ptdf = np.diag(H_f)
    denom = 1.0 - self_ptdf
    is_bridge = active & (np.abs(denom) <= bridge_tol)

    lodf = np.zeros((n_branches, n_branches), dtype=np.float64)
    non_bridge_active = active & (~is_bridge)
    if np.any(non_bridge_active):
        lodf[:, non_bridge_active] = H_f[:, non_bridge_active] / denom[None, non_bridge_active]
    lodf[active_idx, active_idx] = -1.0
    lodf[~active, :] = 0.0
    lodf[:, ~active] = 0.0

    # 5. Branch-to-branch DC electrical distance (average endpoint Thevenin distance)
    branch_elec_dist_dc = np.full((n_branches, n_branches), np.inf, dtype=np.float64)
    if len(active_idx) > 0:
        f_a = from_bus[active_idx]
        t_a = to_bus[active_idx]
        D_br = 0.25 * (
            elec_dist_dc[np.ix_(f_a, f_a)]
            + elec_dist_dc[np.ix_(f_a, t_a)]
            + elec_dist_dc[np.ix_(t_a, f_a)]
            + elec_dist_dc[np.ix_(t_a, t_a)]
        )
        np.fill_diagonal(D_br, 0.0)
        branch_elec_dist_dc[np.ix_(active_idx, active_idx)] = D_br

    return PhysicsMatrices(
        num_buses=n_buses,
        num_branches=n_branches,
        base_mva=base_mva,
        slack_bus=slack_bus,
        from_bus=from_bus,
        to_bus=to_bus,
        in_service=active,
        b_series=b_series,
        B_f=B_f,
        B_bus=B_bus,
        Y_bus=Y_bus,
        ptdf=ptdf,
        lodf=lodf,
        is_bridge=is_bridge,
        elec_dist_dc=elec_dist_dc,
        elec_dist_ac=elec_dist_ac,
        branch_elec_dist_dc=branch_elec_dist_dc,
    )


def compute_glodf(
    matrices: PhysicsMatrices,
    outage_branch_ids: list[int] | np.ndarray,
    tol: float = 1e-6,
) -> tuple[np.ndarray, bool]:
    """
    Compute Generalized LODF (Guler et al. 2007) for an arbitrary simultaneous N-k outage.

    Returns
    -------
    glodf : np.ndarray of shape (L, k)
        Flow shift factors such that f_post = f_pre + glodf @ f_pre[outage_branch_ids].
        Returns zeros if the outage set forms a cut-set (islands the grid).
    is_cutset : bool
        True if removing outage_branch_ids disconnects the grid (singular M matrix).
    """
    idx = np.asarray(outage_branch_ids, dtype=np.int64).reshape(-1)
    k = len(idx)
    if k == 0:
        return np.zeros((matrices.num_branches, 0), dtype=np.float64), False

    # Phi[:, j] = PTDF[:, f_j] - PTDF[:, t_j]
    phi = matrices.ptdf[:, matrices.from_bus[idx]] - matrices.ptdf[:, matrices.to_bus[idx]]
    M = np.eye(k, dtype=np.float64) - phi[idx, :]

    svals = np.linalg.svd(M, compute_uv=False)
    if float(svals.min()) <= tol:
        return np.zeros((matrices.num_branches, k), dtype=np.float64), True

    # Solve glodf = phi @ M^{-1}
    glodf = np.linalg.solve(M.T, phi.T).T
    glodf[idx, :] = -np.eye(k, dtype=np.float64)
    glodf[~matrices.in_service, :] = 0.0
    return glodf, False


def save_physics_matrices_npz(matrices: PhysicsMatrices, out_path: str | Path) -> None:
    """Cache precomputed static matrices to .npz for fast PyTorch / PyG startup."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        num_buses=matrices.num_buses,
        num_branches=matrices.num_branches,
        base_mva=matrices.base_mva,
        slack_bus=matrices.slack_bus,
        from_bus=matrices.from_bus,
        to_bus=matrices.to_bus,
        in_service=matrices.in_service,
        b_series=matrices.b_series,
        B_f=matrices.B_f,
        B_bus=matrices.B_bus,
        Y_bus_real=matrices.Y_bus.real,
        Y_bus_imag=matrices.Y_bus.imag,
        ptdf=matrices.ptdf,
        lodf=matrices.lodf,
        is_bridge=matrices.is_bridge,
        elec_dist_dc=matrices.elec_dist_dc,
        elec_dist_ac=matrices.elec_dist_ac,
        branch_elec_dist_dc=matrices.branch_elec_dist_dc,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute DC PTDF, LODF, and electrical distance matrices from topology.json."
    )
    parser.add_argument(
        "--topology",
        type=str,
        default="data/processed/v0.1/topology.json",
        help="Path to topology.json",
    )
    parser.add_argument("--slack-bus", type=int, default=12, help="0-indexed slack bus ID")
    parser.add_argument(
        "--out-npz",
        type=str,
        default=None,
        help="Optional output .npz path to save computed matrices",
    )
    args = parser.parse_args()

    m = compute_physics_matrices(args.topology, slack_bus=args.slack_bus)
    bridges = np.where(m.is_bridge)[0].tolist()
    off_diag_lodf = m.lodf.copy()
    np.fill_diagonal(off_diag_lodf, 0.0)

    print(f"Loaded topology: {m.num_buses} buses, {m.num_branches} branches (baseMVA={m.base_mva})")
    print(f"PTDF shape           : {m.ptdf.shape} | range=[{m.ptdf.min():.4f}, {m.ptdf.max():.4f}]")
    print(f"LODF shape           : {m.lodf.shape} | off-diag range=[{off_diag_lodf.min():.4f}, {off_diag_lodf.max():.4f}]")
    print(f"Bridge branches (N-1): {bridges}")
    print(
        f"DC Elec. Dist (p.u.) : min_offdiag={m.elec_dist_dc[m.elec_dist_dc > 0].min():.4f}, "
        f"max={m.elec_dist_dc[np.isfinite(m.elec_dist_dc)].max():.4f}"
    )
    print(
        f"AC Elec. Dist (p.u.) : min_offdiag={m.elec_dist_ac[m.elec_dist_ac > 0].min():.4f}, "
        f"max={m.elec_dist_ac[np.isfinite(m.elec_dist_ac)].max():.4f}"
    )

    if args.out_npz:
        save_physics_matrices_npz(m, args.out_npz)
        print(f"Saved matrices -> {args.out_npz}")


if __name__ == "__main__":
    main()
