from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.topology as top
from pandapower.toolbox import select_subnet

from src.io_utils import BranchMap, ElemType, fast_clone_net


TerminalState = Literal["STABLE", "VOLTAGE_COLLAPSE", "ISLAND_BLACKOUT", "MAX_DEPTH"]

_TERMINAL_PRIORITY: dict[TerminalState, int] = {
    "STABLE": 0,
    "MAX_DEPTH": 1,
    "ISLAND_BLACKOUT": 2,
    "VOLTAGE_COLLAPSE": 3,
}


@dataclass
class SimConfig:
    dP_limit: float = 0.15
    P_overhead: float = 0.05
    v_min_pu: float = 0.90
    uvls_per_step: float = 0.05
    uvls_max_steps: int = 5
    overload_pct: float = 100.0
    trip_mode: Literal["single_max", "simultaneous"] = "single_max"
    max_depth: int = 30
    record_intermediate_states: bool = False


@dataclass
class CascadeEvent:
    stage: int
    branch_id: int
    elem_type: ElemType
    pp_idx: int
    loading_pct: float
    island_buses: tuple[int, ...]


@dataclass
class StageState:
    stage: int
    bus_energized: list[bool]
    bus_island_id: list[int]
    bus_vm_pu: list[float]
    bus_va_deg: list[float]
    bus_p_mw: list[float]
    bus_q_mvar: list[float]
    branch_in_service: list[bool]
    branch_p_from_mw: list[float]
    branch_q_from_mvar: list[float]
    branch_loading_pct: list[float]
    stage_trip_branch_ids: list[int]
    stage_collapsed: bool


@dataclass
class CascadeResult:
    init_branch_ids: list[int]
    events: list[CascadeEvent] = field(default_factory=list)
    stage_states: list[StageState] = field(default_factory=list)
    terminal_state: TerminalState = "STABLE"
    shed_tripped_mw: float = 0.0
    shed_ufls_mw: float = 0.0
    shed_uvls_mw: float = 0.0
    shed_collapse_mw: float = 0.0
    total_load_mw: float = 0.0
    pf_calls: int = 0
    nr_auto_calls: int = 0
    nr_flat_calls: int = 0
    iwamoto_calls: int = 0
    num_islands_final: int = 1

    def escalate_terminal(self, state: TerminalState) -> None:
        if _TERMINAL_PRIORITY[state] > _TERMINAL_PRIORITY[self.terminal_state]:
            self.terminal_state = state


class _GridStateBuffer:
    """Maintains a full-grid snapshot across stages so stabilized islands carry forward."""

    def __init__(self, base_net: pp.pandapowerNet, branch_map: BranchMap) -> None:
        self.bus_order = sorted(int(b) for b in base_net.bus.index)
        self.bus_pos = {b: i for i, b in enumerate(self.bus_order)}
        self.branch_map = branch_map

        n_bus = len(self.bus_order)
        n_br = len(branch_map)

        self.bus_energized = np.ones(n_bus, dtype=bool)
        self.bus_island_id = np.full(n_bus, self.bus_order[0], dtype=np.int32)
        self.bus_vm_pu = np.zeros(n_bus, dtype=np.float32)
        self.bus_va_deg = np.zeros(n_bus, dtype=np.float32)
        self.bus_p_mw = np.zeros(n_bus, dtype=np.float32)
        self.bus_q_mvar = np.zeros(n_bus, dtype=np.float32)

        self.branch_in_service = np.ones(n_br, dtype=bool)
        self.branch_p_from_mw = np.zeros(n_br, dtype=np.float32)
        self.branch_q_from_mvar = np.zeros(n_br, dtype=np.float32)
        self.branch_loading_pct = np.zeros(n_br, dtype=np.float32)

    def mark_branches_out(self, branch_ids: list[int]) -> None:
        for bid in branch_ids:
            self.branch_in_service[bid] = False
            self.branch_p_from_mw[bid] = 0.0
            self.branch_q_from_mvar[bid] = 0.0
            self.branch_loading_pct[bid] = 0.0

    def update_surviving_island(self, sub: pp.pandapowerNet, island_buses: list[int]) -> None:
        island_tag = int(min(island_buses))
        for b in island_buses:
            pos = self.bus_pos[int(b)]
            row = sub.res_bus.loc[b]
            self.bus_energized[pos] = True
            self.bus_island_id[pos] = island_tag
            self.bus_vm_pu[pos] = float(row["vm_pu"])
            self.bus_va_deg[pos] = float(row["va_degree"])
            self.bus_p_mw[pos] = float(row["p_mw"])
            self.bus_q_mvar[pos] = float(row["q_mvar"])

        for idx in sub.line.index:
            bid = self.branch_map.to_branch_id("line", int(idx))
            if bool(sub.line.loc[idx, "in_service"]):
                row = sub.res_line.loc[idx]
                self.branch_in_service[bid] = True
                self.branch_p_from_mw[bid] = float(row["p_from_mw"])
                self.branch_q_from_mvar[bid] = float(row["q_from_mvar"])
                self.branch_loading_pct[bid] = float(row["loading_percent"])
            else:
                self.mark_branches_out([bid])

        for idx in sub.trafo.index:
            bid = self.branch_map.to_branch_id("trafo", int(idx))
            if bool(sub.trafo.loc[idx, "in_service"]):
                row = sub.res_trafo.loc[idx]
                self.branch_in_service[bid] = True
                self.branch_p_from_mw[bid] = float(row["p_hv_mw"])
                self.branch_q_from_mvar[bid] = float(row["q_hv_mvar"])
                self.branch_loading_pct[bid] = float(row["loading_percent"])
            else:
                self.mark_branches_out([bid])

    def zero_dead_island(self, sub: pp.pandapowerNet, island_buses: list[int]) -> None:
        for b in island_buses:
            pos = self.bus_pos[int(b)]
            self.bus_energized[pos] = False
            self.bus_island_id[pos] = -1
            self.bus_vm_pu[pos] = 0.0
            self.bus_va_deg[pos] = 0.0
            self.bus_p_mw[pos] = 0.0
            self.bus_q_mvar[pos] = 0.0

        dead_bids = [
            self.branch_map.to_branch_id("line", int(idx)) for idx in sub.line.index
        ] + [
            self.branch_map.to_branch_id("trafo", int(idx)) for idx in sub.trafo.index
        ]
        self.mark_branches_out(dead_bids)

    def freeze(
        self, stage: int, stage_trip_branch_ids: list[int], stage_collapsed: bool
    ) -> StageState:
        return StageState(
            stage=stage,
            bus_energized=self.bus_energized.tolist(),
            bus_island_id=self.bus_island_id.tolist(),
            bus_vm_pu=self.bus_vm_pu.tolist(),
            bus_va_deg=self.bus_va_deg.tolist(),
            bus_p_mw=self.bus_p_mw.tolist(),
            bus_q_mvar=self.bus_q_mvar.tolist(),
            branch_in_service=self.branch_in_service.tolist(),
            branch_p_from_mw=self.branch_p_from_mw.tolist(),
            branch_q_from_mvar=self.branch_q_from_mvar.tolist(),
            branch_loading_pct=self.branch_loading_pct.tolist(),
            stage_trip_branch_ids=list(stage_trip_branch_ids),
            stage_collapsed=stage_collapsed,
        )


def _ensure_island_slack(sub: pp.pandapowerNet) -> bool:
    """Ensure active power slack exists; exclude 0-MW synchronous condensers."""
    active_eg = sub.ext_grid[sub.ext_grid["in_service"]]
    active_gens = sub.gen[sub.gen["in_service"]]
    # Only generators with positive Pmax can supply active power / serve as slack
    power_gens = active_gens[active_gens["max_p_mw"] > 1e-6]

    if len(active_eg) == 0 and len(power_gens) == 0:
        return False

    if not sub.gen.empty:
        sub.gen["slack_weight"] = 0.0
        sub.gen.loc[sub.gen["max_p_mw"] <= 1e-6, "slack"] = False
        if len(power_gens) > 0:
            sub.gen.loc[power_gens.index, "slack_weight"] = power_gens["max_p_mw"]

    if not sub.ext_grid.empty:
        sub.ext_grid["slack_weight"] = 0.0
        if len(active_eg) > 0:
            if "max_p_mw" in sub.ext_grid.columns:
                w = sub.ext_grid.loc[active_eg.index, "max_p_mw"].fillna(100.0).clip(lower=1.0)
            else:
                w = 100.0
            sub.ext_grid.loc[active_eg.index, "slack_weight"] = w

    if len(active_eg) == 0 and not power_gens["slack"].any():
        sub.gen["slack"] = False
        ordered = power_gens.assign(_idx=power_gens.index).sort_values(
            by=["max_p_mw", "_idx"], ascending=[False, True]
        )
        sub.gen.loc[ordered.index[0], "slack"] = True

    return True


def _island_power_totals(sub: pp.pandapowerNet) -> tuple[float, float, float]:
    """Return (P_load, P_gen_curr, P_gen_max) across gen, sgen, and ext_grid."""
    p_load = float(sub.load.loc[sub.load["in_service"], "p_mw"].sum())

    active_gens = sub.gen[sub.gen["in_service"]]
    p_gen = float(active_gens["p_mw"].sum())
    p_max = float(active_gens["max_p_mw"].sum())

    if not sub.sgen.empty:
        active_sgens = sub.sgen[sub.sgen["in_service"]]
        if len(active_sgens) > 0:
            p_gen += float(active_sgens["p_mw"].sum())
            if "max_p_mw" in active_sgens.columns:
                sg_max = active_sgens["max_p_mw"].fillna(active_sgens["p_mw"]).clip(lower=0.0)
                p_max += float(sg_max.sum())
            else:
                p_max += float(active_sgens["p_mw"].clip(lower=0.0).sum())

    active_eg = sub.ext_grid[sub.ext_grid["in_service"]]
    if len(active_eg) > 0:
        if hasattr(sub, "res_ext_grid") and not sub.res_ext_grid.empty:
            eg_p = float(sub.res_ext_grid.loc[active_eg.index, "p_mw"].fillna(0.0).sum())
        else:
            eg_p = 0.0
        if "max_p_mw" in active_eg.columns:
            eg_max = float(active_eg["max_p_mw"].fillna(1e4).sum())
        else:
            eg_max = 1e4
        p_gen += max(eg_p, 0.0)
        p_max += eg_max

    return p_load, p_gen, p_max



def _scale_island_loads(sub: pp.pandapowerNet, factor: float) -> float:
    mask = sub.load["in_service"]
    before = float(sub.load.loc[mask, "p_mw"].sum())
    sub.load.loc[mask, "p_mw"] *= factor
    sub.load.loc[mask, "q_mvar"] *= factor
    after = float(sub.load.loc[mask, "p_mw"].sum())
    return max(0.0, before - after)


def _apply_frequency_control(
    sub: pp.pandapowerNet, cfg: SimConfig, res: CascadeResult
) -> bool:
    """Apply proportional UFLS or smallest-generator tripping across gen and sgen."""
    p_load, p_gen, p_max = _island_power_totals(sub)
    if p_load <= 1e-6 or p_max <= 1e-6:
        res.shed_tripped_mw += p_load
        if p_load > 1e-6:
            res.escalate_terminal("ISLAND_BLACKOUT")
        return False

    rel_increase = (p_load - p_gen) / max(p_gen, 1e-6)
    max_serveable = p_max / (1.0 + cfg.P_overhead)

    if rel_increase > cfg.dP_limit or p_load > max_serveable:
        target_load = max(0.0, min(p_gen * (1.0 + cfg.dP_limit), max_serveable))
        factor = target_load / p_load if p_load > 0.0 else 0.0
        res.shed_ufls_mw += _scale_island_loads(sub, factor)
        if target_load <= 1e-6:
            res.escalate_terminal("ISLAND_BLACKOUT")
            return False
        return True

    rel_decrease = (p_gen - p_load) / max(p_gen, 1e-6)
    while rel_decrease > cfg.dP_limit:
        # Build candidates from online sgen and active-power gen (exclude 0-MW syncond)
        candidates: list[tuple[float, int, str, int]] = []
        if not sub.sgen.empty:
            for idx, row in sub.sgen[sub.sgen["in_service"] & (sub.sgen["p_mw"] > 1e-6)].iterrows():
                candidates.append((float(row["p_mw"]), 0, "sgen", int(idx)))

        active_power_gens = sub.gen[sub.gen["in_service"] & (sub.gen["p_mw"] > 1e-6)]
        has_ext_grid = bool(sub.ext_grid["in_service"].any()) if not sub.ext_grid.empty else False
        # Keep at least one voltage-controlling active gen alive if no ext_grid is present
        if has_ext_grid or len(active_power_gens) > 1:
            for idx, row in active_power_gens.iterrows():
                candidates.append((float(row["p_mw"]), 1, "gen", int(idx)))

        if not candidates:
            break

        # Deterministic sort: smallest MW first, prefer tripping sgen before gen on ties
        candidates.sort()
        _, _, kind, unit_idx = candidates[0]
        if kind == "sgen":
            sub.sgen.loc[unit_idx, "in_service"] = False
        else:
            sub.gen.loc[unit_idx, "in_service"] = False

        p_load, p_gen, p_max = _island_power_totals(sub)
        if p_gen <= 1e-6:
            res.shed_tripped_mw += p_load
            res.escalate_terminal("ISLAND_BLACKOUT")
            return False
        rel_decrease = (p_gen - p_load) / p_gen

    if not _ensure_island_slack(sub):
        res.shed_tripped_mw += float(sub.load.loc[sub.load["in_service"], "p_mw"].sum())
        res.escalate_terminal("ISLAND_BLACKOUT")
        return False
    return True



def _solve_ac_pf_proxy_free(sub: pp.pandapowerNet, res: CascadeResult) -> bool:
    """Escalating AC-PF solver with reactive limits and zero OPF proxy."""
    attempts = [
        ("nr_auto", dict(algorithm="nr", init="auto", max_iteration=30)),
        ("nr_flat", dict(algorithm="nr", init="flat", max_iteration=40)),
        ("iwamoto", dict(algorithm="iwamoto_nr", init="flat", max_iteration=50)),
    ]
    for name, kwargs in attempts:
        res.pf_calls += 1
        if name == "nr_auto":
            res.nr_auto_calls += 1
        elif name == "nr_flat":
            res.nr_flat_calls += 1
        else:
            res.iwamoto_calls += 1

        try:
            pp.runpp(
                sub,
                enforce_q_lims=True,
                distributed_slack=True,
                check_connectivity=False,
                **kwargs,
            )
            if sub.converged:
                return True
        except Exception:
            continue

    return False


def _apply_uvls_loop(
    sub: pp.pandapowerNet, cfg: SimConfig, res: CascadeResult
) -> bool:
    """Local iterative Under-Voltage Load Shedding strictly at low-voltage buses."""
    uvls_counts: dict[int, int] = {}
    initial_bus_p = sub.load.loc[sub.load["in_service"]].groupby("bus")["p_mw"].sum().to_dict()

    while True:
        low_v_buses = sorted(sub.res_bus[sub.res_bus["vm_pu"] < cfg.v_min_pu].index.tolist())
        acted = False

        for bus in low_v_buses:
            bus_loads = sub.load[(sub.load["bus"] == bus) & (sub.load["in_service"])]
            cur_p = float(bus_loads["p_mw"].sum())
            if cur_p <= 1e-6:
                continue

            step = uvls_counts.get(bus, 0) + 1
            uvls_counts[bus] = step
            acted = True

            if step > cfg.uvls_max_steps:
                sub.load.loc[bus_loads.index, "p_mw"] = 0.0
                sub.load.loc[bus_loads.index, "q_mvar"] = 0.0
                sub.load.loc[bus_loads.index, "in_service"] = False
                res.shed_uvls_mw += cur_p
            else:
                shed_target = min(cur_p, initial_bus_p.get(bus, cur_p) * cfg.uvls_per_step)
                keep_ratio = max(0.0, (cur_p - shed_target) / cur_p)
                sub.load.loc[bus_loads.index, "p_mw"] *= keep_ratio
                sub.load.loc[bus_loads.index, "q_mvar"] *= keep_ratio
                res.shed_uvls_mw += shed_target

        if not acted:
            return True

        if not _solve_ac_pf_proxy_free(sub, res):
            rem_load = float(sub.load.loc[sub.load["in_service"], "p_mw"].sum())
            res.shed_collapse_mw += rem_load
            res.escalate_terminal("VOLTAGE_COLLAPSE")
            return False


def _find_overloaded_branches(
    sub: pp.pandapowerNet, branch_map: BranchMap, threshold_pct: float
) -> list[tuple[int, ElemType, int, float]]:
    """Return overloaded branches sorted deterministically by loading desc, then branch_id asc."""
    overloaded: list[tuple[int, ElemType, int, float]] = []

    if not sub.res_line.empty:
        mask = sub.line["in_service"] & (sub.res_line["loading_percent"] > threshold_pct)
        for idx in sub.res_line.index[mask]:
            loading = float(sub.res_line.loc[idx, "loading_percent"])
            bid = branch_map.to_branch_id("line", int(idx))
            overloaded.append((bid, "line", int(idx), loading))

    if not sub.res_trafo.empty:
        mask = sub.trafo["in_service"] & (sub.res_trafo["loading_percent"] > threshold_pct)
        for idx in sub.res_trafo.index[mask]:
            loading = float(sub.res_trafo.loc[idx, "loading_percent"])
            bid = branch_map.to_branch_id("trafo", int(idx))
            overloaded.append((bid, "trafo", int(idx), loading))

    # Deterministic tie-breaking across machines and parallel workers
    overloaded.sort(key=lambda x: (-round(x[3], 6), x[0]))
    return overloaded


def _extract_islands(net: pp.pandapowerNet) -> list[list[int]]:
    """Fast pure-Python connected components over active lines and transformers."""
    active_buses = [int(b) for b in net.bus.index[net.bus["in_service"]]]
    if not active_buses:
        return []
    adj: dict[int, list[int]] = {b: [] for b in active_buses}

    if not net.line.empty:
        for ok, u, v in zip(
            net.line["in_service"].to_numpy(),
            net.line["from_bus"].to_numpy(),
            net.line["to_bus"].to_numpy(),
        ):
            if ok:
                ui, vi = int(u), int(v)
                if ui in adj and vi in adj:
                    adj[ui].append(vi)
                    adj[vi].append(ui)

    if not net.trafo.empty:
        for ok, u, v in zip(
            net.trafo["in_service"].to_numpy(),
            net.trafo["hv_bus"].to_numpy(),
            net.trafo["lv_bus"].to_numpy(),
        ):
            if ok:
                ui, vi = int(u), int(v)
                if ui in adj and vi in adj:
                    adj[ui].append(vi)
                    adj[vi].append(ui)

    visited: set[int] = set()
    islands: list[list[int]] = []
    for start in active_buses:
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        visited.add(start)
        while stack:
            node = stack.pop()
            comp.append(node)
            for nb in adj[node]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comp.sort()
        islands.append(comp)

    islands.sort(key=lambda b: b[0])
    return islands


def validate_base_case(
    net: pp.pandapowerNet,
    v_min_pu: float = 0.95,
    v_max_pu: float = 1.05,
    max_pre_loading_pct: float = 99.9,
) -> bool:
    """Verify pre-contingency operating point converges with zero violations."""
    try:
        pp.runpp(net, algorithm="nr", enforce_q_lims=True, distributed_slack=False)
    except Exception:
        return False

    if not net.converged:
        return False

    vm = net.res_bus["vm_pu"]
    if bool((vm < v_min_pu).any() or (vm > v_max_pu).any()):
        return False

    if not net.res_line.empty and float(net.res_line["loading_percent"].max()) > max_pre_loading_pct:
        return False
    if not net.res_trafo.empty and float(net.res_trafo["loading_percent"].max()) > max_pre_loading_pct:
        return False

    return True


def simulate_cascade(
    converged_base_net: pp.pandapowerNet,
    init_branch_ids: list[int],
    branch_map: BranchMap,
    cfg: SimConfig | None = None,
) -> CascadeResult:
    """
    Run proxy-free AC-QSS cascade simulation stage-by-stage across islands.
    `converged_base_net` must already have converged base-case AC power flow results.
    """
    cfg = cfg or SimConfig()
    net = fast_clone_net(converged_base_net)

    res = CascadeResult(
        init_branch_ids=sorted(int(b) for b in init_branch_ids),
        total_load_mw=float(net.load.loc[net.load["in_service"], "p_mw"].sum()),
    )

    state_buf = (
        _GridStateBuffer(net, branch_map) if cfg.record_intermediate_states else None
    )

    # Apply initiating N-k branch outages (stage 0)
    for bid in res.init_branch_ids:
        elem_type, pp_idx = branch_map.to_elem(bid)
        if elem_type == "line":
            net.line.loc[pp_idx, "in_service"] = False
        else:
            net.trafo.loc[pp_idx, "in_service"] = False

    if state_buf is not None:
        state_buf.mark_branches_out(res.init_branch_ids)

    # Stage-by-stage queue of active island subnets ensures chronological ordering across islands
    active_subnets: list[pp.pandapowerNet] = [net]
    final_island_count = 0

    for stage in range(1, cfg.max_depth + 1):
        next_subnets: list[pp.pandapowerNet] = []
        stage_events: list[CascadeEvent] = []
        stage_collapsed = False

        for current_net in active_subnets:
            islands = _extract_islands(current_net)
            for island_buses in islands:
                if len(islands) == 1 and len(island_buses) == len(current_net.bus):
                    sub = current_net
                else:
                    sub = select_subnet(current_net, buses=island_buses, include_results=True)

                if not _ensure_island_slack(sub):
                    dead_load = float(sub.load.loc[sub.load["in_service"], "p_mw"].sum())
                    res.shed_tripped_mw += dead_load
                    if dead_load > 1e-6:
                        res.escalate_terminal("ISLAND_BLACKOUT")
                        stage_collapsed = True
                    if state_buf is not None:
                        state_buf.zero_dead_island(sub, island_buses)
                    continue

                island_load_before = float(sub.load.loc[sub.load["in_service"], "p_mw"].sum())
                if not _apply_frequency_control(sub, cfg, res):
                    if island_load_before > 1e-6:
                        stage_collapsed = True
                    if state_buf is not None:
                        state_buf.zero_dead_island(sub, island_buses)
                    continue

                if not _solve_ac_pf_proxy_free(sub, res):
                    rem_load = float(sub.load.loc[sub.load["in_service"], "p_mw"].sum())
                    res.shed_collapse_mw += rem_load
                    res.escalate_terminal("VOLTAGE_COLLAPSE")
                    stage_collapsed = True
                    if state_buf is not None:
                        state_buf.zero_dead_island(sub, island_buses)
                    continue

                if not _apply_uvls_loop(sub, cfg, res):
                    stage_collapsed = True
                    if state_buf is not None:
                        state_buf.zero_dead_island(sub, island_buses)
                    continue

                # Island converged cleanly: record solved state before tripping branches
                if state_buf is not None:
                    state_buf.update_surviving_island(sub, island_buses)

                overloaded = _find_overloaded_branches(sub, branch_map, cfg.overload_pct)
                if not overloaded:
                    final_island_count += 1
                    continue

                to_trip = overloaded[:1] if cfg.trip_mode == "single_max" else overloaded
                for bid, elem_type, pp_idx, loading_pct in to_trip:
                    if elem_type == "line":
                        sub.line.loc[pp_idx, "in_service"] = False
                    else:
                        sub.trafo.loc[pp_idx, "in_service"] = False
                    stage_events.append(
                        CascadeEvent(
                            stage=stage,
                            branch_id=bid,
                            elem_type=elem_type,
                            pp_idx=pp_idx,
                            loading_pct=loading_pct,
                            island_buses=tuple(island_buses),
                        )
                    )

                next_subnets.append(sub)

        # Deterministic ordering within the same stage across multiple islands
        stage_events.sort(key=lambda e: (-round(e.loading_pct, 6), e.branch_id))
        res.events.extend(stage_events)

        if state_buf is not None:
            tripped_now = [int(e.branch_id) for e in stage_events]
            res.stage_states.append(
                state_buf.freeze(
                    stage=stage,
                    stage_trip_branch_ids=tripped_now,
                    stage_collapsed=stage_collapsed,
                )
            )
            if tripped_now:
                state_buf.mark_branches_out(tripped_now)

        if not next_subnets:
            active_subnets = []
            break
        active_subnets = next_subnets

    if active_subnets:
        res.escalate_terminal("MAX_DEPTH")
        final_island_count += len(active_subnets)

    res.num_islands_final = max(final_island_count, 0)
    return res
