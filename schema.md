# IEEE 24-Bus Cascade Sequence Dataset — Units, Sign Conventions & Schema Reference

This document defines the physical reference system, engineering units, sign conventions, Parquet/JSON schemas, and end-to-end attribute lineage from raw PowerGraph `.mat` files to the generated proxy-free AC-QSS cascading failure sequence dataset.

---

## 1. Reference Grid & Modeling Conventions

* **System:** IEEE 24-Bus Reliability Test System (`System.m` / MATPOWER `case24_ieee_rts`, `baseMVA = 100.0 MVA`).
* **Dimensions:**
  * **24 buses:** 0-indexed `bus_id` (`0..23`), mapping directly to 1-indexed MATPOWER rows `bus_i - 1`.
  * **17 loads:** `net.load` (indices `0..16`).
  * **33 generating units:** `32` units in `net.gen` (including the `0 MW` synchronous condenser on Bus 14 / `bus_id = 13`) + `1` slack unit in `net.ext_grid` on Bus 13 (`bus_id = 12`, co-located with two `net.gen` U197 units).
  * **1 shunt reactor:** Bus 6 (`bus_id = 5`), `100 Mvar` inductive absorption.
  * **38 branches:** Canonical unified `branch_id` (`0..37`) frozen in `topology.json`:
    * `0..32`: 33 transmission lines (`net.line`, sorted by index).
    * `33..37`: 5 transformers (`net.trafo`, sorted by index).
* **Exclusion of PowerGraph `EDGE INDEX` / `EDGE ATTRIBUTES`:** Those 92 rows encode the bus admittance matrix $Y_{\text{bus}}$ (24 self-loops + 68 directed edges = 34 unique bus pairs), which merges the four parallel double-circuit corridors (15–21, 18–21, 19–20, 20–23). Branch topology is loaded directly from `case24_ieee_rts` / `System.m` so all 38 individual branches remain addressable for $N-k$ contingencies.

### Why `XOPF` + `YPOLAROPF` Are Used (Not `XPF` + `YPOLARPF`)

Using `XOPF` and `YPOLAROPF` **does not** introduce an OPF proxy into cascading failures. Both file pairs describe the exact same pre-contingency ($N-0$) operating point, and all post-contingency redistribution runs strictly through the proxy-free AC-QSS simulator (`src/simulator.py`). `XOPF` + `YPOLAROPF` are required solely to reconstruct unmasked pre-fault loads and generation:

1. **Co-located generation and load:** Eight buses (Buses 1, 2, 7, 13, 14, 15, 16, 18) host both generators and loads. `XPF` collapses them into net injection $P_g - P_d$, losing individual $P_d$ and $P_g$.
2. **Masked slack load:** `XPF` zeroes out both $P$ and $Q$ on Slack Bus 13, erasing its local load.
3. **Physical protection requirements:** UFLS and UVLS shed customer load ($P_d, Q_d$) only; over-frequency control trips active generators ($P_g$) only; reserve margins depend on $P_{\max} - P_g$; and Demand Not Served (DNS) requires exact bus-level $P_d$.

---

## 2. Sign Conventions Across Pipeline Layers

> **ML Feature Engineering Warning:** `states.parquet` and `step_states.parquet` store `bus_p_mw` and `bus_q_mvar` directly from `pandapower` (`net.res_bus`), which uses the **passive (load) sign convention** ($P_{\text{bus}} = P_d - P_g$). A pure generator bus exporting `300 MW` appears as **`-300.0`**, while a pure load bus consuming `96.68 MW` appears as **`+96.68`**. This is the exact negation of PowerGraph's `XPF` convention.

| Quantity | Positive (`+`) Meaning | Negative (`-`) Meaning | Represents Physical Direction? |
| :--- | :--- | :--- | :--- |
| **Active Load (`Pd`)** | Power consumed by load (`System.m`, `net.load`, input Parquet) | Power withdrawn from bus (PowerGraph `XOPF` injection view) | Flow relative to bus (convention-dependent) |
| **Reactive Load (`Qd`)** | Inductive (lagging) reactive demand (`System.m`, `net.load`) | Capacitive (leading) demand, or negative injection in `XOPF` | Reactive exchange (inductive vs. capacitive) |
| **Active Gen (`Pg`)** | Active power injected into bus (`YPOLAROPF`, `System.m`, `net.gen`) | Motor/pumping load (none in IEEE 24-bus) | Injection into bus |
| **Reactive Gen (`Qg`)** | Over-excited: injecting vars into grid | Under-excited: absorbing vars from grid | Reactive exchange (supply vs. absorb) |
| **Net Bus Power (`P_net` / `bus_p_mw`)** | **PowerGraph `XPF`:** net export ($P_g > P_d$). **`pandapower` `res_bus`:** net consumption ($P_d > P_g$) | **PowerGraph `XPF`:** net import ($P_d > P_g$). **`pandapower` `res_bus`:** net export ($P_g > P_d$) | Net bus flow (**opposite sign in `pandapower`**) |
| **Branch Flow (`p_from`, `q_from`)** | Flows **`from_bus` -> `to_bus`** (`hv_bus` -> `lv_bus` for trafos) | Flows **`to_bus` -> `from_bus`** (`lv_bus` -> `hv_bus` for trafos) | **Yes** — physical flow direction along canonical edge |
| **Voltage Angle (`Va`)** | Phase **leads** the island slack bus (`0 deg`); typically exporting area | Phase **lags** the island slack bus; typically importing area | Relative phase (active power flows high-to-low angle) |
| **Voltage Mag (`Vm`) & Loading (`%`)** | Non-negative scalar magnitude (`0.0` only when de-energized) | Never negative | No — magnitude only |
| **Shunt Susceptance (`Bs` / `q_mvar`)** | **MATPOWER `Bs`:** capacitive (injecting vars). **`pandapower` `shunt.q_mvar`:** inductive (absorbing vars) | **MATPOWER `Bs`:** inductive reactor (Bus 6 `-100 Mvar`). **`pandapower`:** capacitive | Reactive exchange (**opposite sign in `pandapower`**) |
| **Island ID (`bus_island_id`)** | Lowest `bus_id` (`0..23`) in the energized connected component | `-1` sentinel indicating a de-energized / blacked-out bus | No — categorical component ID |

---

## 3. Stage 1 — Source PowerGraph Schema (`.mat`)

PowerGraph IEEE 24-bus OPF files store values in **engineering units** (not per-unit power). Each 1-indexed row `1..24` maps to `bus_id = row - 1`.

| File | Shape | Col 0 | Col 1 | Col 2 | Col 3 | Units | Sign Convention |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `XOPF.mat` | `(N, 24, 4)` | `-Pd` | `-Qd` | `0` | `bus_type` (`1`=PQ, `2`=PV, `3`=Slack) | MW, Mvar, —, enum | Load negative |
| `YPOLAROPF.mat` | `(N, 24, 4)` | `Pg` | `Qg` | `Vm` | `Va` | MW, Mvar, p.u., deg | Gen positive |

---

## 4. Stage 2 — Simulator Input Schema

**File:** `data/raw/ieee24_operating_points.parquet`  
**Produced by:** `scripts/convert_powergraph.py`  
**Granularity:** 1 row per 15-minute operating point (`snapshot_id = 0..N-1`).

| Column | Arrow Type | Length | Unit | Sign / Range | Source Formula |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `snapshot_id` | `int64` | scalar | — | `0 .. N-1` | Sample index `t` in `.mat` |
| `timestamp` | `timestamp[ns]` | scalar | — | 15-min steps | `pd.date_range(freq="15min")` |
| `load_p_mw` | `list<float64>` | 17 | MW | `>= 0` (consumed) | `max(-XOPF[t, load_buses, 0], 0)` |
| `load_q_mvar` | `list<float64>` | 17 | Mvar | `+` = inductive | `-XOPF[t, load_buses, 1]` |
| `gen_p_mw` | `list<float64>` | 32 | MW | `[Pmin, Pmax]` (injected) | `YPOLAROPF[t, b, 0]` allocated across co-located `net.gen` (+ `ext_grid` on Bus 13) proportionally to headroom |
| `gen_vm_pu` | `list<float64>` | 32 | p.u. | `~0.95 .. 1.05` | `YPOLAROPF[t, gen_buses, 2]` (optional; overrides static `case24` setpoints) |
| `ext_grid_vm_pu` | `list<float64>` | 1 | p.u. | `~0.95 .. 1.05` | `YPOLAROPF[t, 12, 2]` (optional; Slack Bus 13 setpoint) |

*(Note: `np.float32.tolist()` converts scalars to Python `float`, so PyArrow stores list elements as `float64` unless an explicit `pa.schema` enforces `float32`.)*

---

## 5. Stage 3 — Generated Dataset Output Schemas

All files reside under `data/processed/<dataset_version>/`.

### 5.1 `topology.json` (Static Graph Metadata)

Freezes canonical `0..23` bus ordering and `0..37` unified branch IDs (`line` + `trafo`) shared across all Parquet tables.

```json
{
  "system": "case24_ieee_rts",
  "num_buses": 24,
  "num_branches": 38,
  "num_lines": 33,
  "num_trafos": 5,
  "buses": [
    { "bus_id": 0, "vn_kv": 138.0 }
  ],
  "branches": [
    {
      "branch_id": 0,
      "elem_type": "line",
      "pp_idx": 0,
      "from_bus": 0,
      "to_bus": 1,
      "rate_a_mva": 175.0
    }
  ]
}
```

* `buses[].vn_kv`: nominal voltage in kV (`138.0` or `230.0`).
* `branches[].from_bus`, `to_bus`: reference direction for positive flow (`hv_bus` -> `lv_bus` for `elem_type == "trafo"`).
* `branches[].rate_a_mva`: normal thermal rating in MVA (`175.0`, `400.0`, or `500.0`).

### 5.2 `states.parquet` (Pre-Contingency Operating States — ML Input)

**Primary key:** `snapshot_id` (1 row per operating point passing `validate_base_case()`).

| Column | Arrow Type | Length | Unit | Sign / Notes |
| :--- | :--- | :--- | :--- | :--- |
| `snapshot_id` | `int64` | scalar | — | Primary key |
| `timestamp` | `timestamp[ns]` | scalar | — | 15-min timestamp |
| `total_load_mw` | `float64` | scalar | MW | Non-negative sum of active loads |
| `bus_vm_pu` | `list<float64>` | 24 | p.u. | Positive (`~0.95..1.05`), sorted `bus_id` `0..23` |
| `bus_va_deg` | `list<float64>` | 24 | deg | Signed relative to Bus 13 (`0 deg`) |
| `bus_p_mw` | `list<float64>` | 24 | MW | **Passive convention:** `+` load, `-` gen |
| `bus_q_mvar` | `list<float64>` | 24 | Mvar | **Passive convention:** `+` absorb, `-` inject |
| `branch_p_from_mw` | `list<float64>` | 38 | MW | `+` = `from_bus` -> `to_bus`; `-` = reverse (`branch_id` `0..37`) |
| `branch_q_from_mvar` | `list<float64>` | 38 | Mvar | `+` = `from_bus` -> `to_bus`; `-` = reverse (`branch_id` `0..37`) |
| `branch_loading_pct` | `list<float64>` | 38 | % | Non-negative magnitude relative to `rate_a_mva` |

### 5.3 `sequences.parquet` (Cascade Trajectories — ML Input & Target)

**Primary key:** `sample_id` | **Foreign key:** `snapshot_id`  
Rows are deterministically sorted by `(snapshot_id, contingency_order, init_branch_ids)` before assigning `sample_id`.

| Column | Arrow Type | Length / Values | Unit | Description |
| :--- | :--- | :--- | :--- | :--- |
| `sample_id` | `int64` | `0 .. M-1` | — | Primary scenario identifier |
| `snapshot_id` | `int64` | Foreign key | — | Links to `states.parquet` |
| `timestamp` | `timestamp[ns]` | scalar | — | Snapshot timestamp |
| `contingency_order` | `int64` | `1, 2, ...` | count | Number of initiating outages ($k$ in $N-k$) |
| `init_branch_ids` | `list<int64>` | length $k$ | ID (`0..37`) | Sorted stage-0 tripped branches (ML input) |
| `trip_branch_ids` | `list<int64>` | `0 .. 30` | ID (`0..37`) | Ordered secondary tripped branches; `[]` if no cascade (ML target) |
| `trip_stages` | `list<int64>` | same as above | stage (`1..30`) | Cascade stage index at which each branch tripped |
| `cascade_length` | `int64` | `0 .. 30` | count | `len(trip_branch_ids)` |
| `terminal_state` | `string` | Enum (4 values) | — | `"STABLE"`, `"VOLTAGE_COLLAPSE"`, `"ISLAND_BLACKOUT"`, or `"MAX_DEPTH"` |

### 5.4 `step_states.parquet` (Optional Per-Stage Intermediate States — Autoregressive ML)

**Composite key:** `(sample_id, stage)` for `stage >= 1`.  
Emitted when `simulator.record_intermediate_states: true`. Stabilized islands carry their last converged state forward; de-energized or collapsed islands are zeroed.

| Column | Arrow Type | Length | Unit | Sign / De-energized Value |
| :--- | :--- | :--- | :--- | :--- |
| `sample_id` | `int64` | scalar | — | Foreign key -> `sequences.parquet` |
| `snapshot_id` | `int64` | scalar | — | Foreign key -> `states.parquet` |
| `stage` | `int64` | scalar | stage (`1..30`) | Post-redistribution stage index (`stage = 1` follows `init_branch_ids`) |
| `bus_energized` | `list<bool>` | 24 | bool | `False` if bus is in a blacked-out or collapsed island |
| `bus_island_id` | `list<int64>` | 24 | ID | Lowest `bus_id` in energized component; `-1` if de-energized |
| `bus_vm_pu` | `list<float64>` | 24 | p.u. | Post-PF voltage magnitude; `0.0` if de-energized |
| `bus_va_deg` | `list<float64>` | 24 | deg | Post-PF voltage angle; `0.0` if de-energized |
| `bus_p_mw` | `list<float64>` | 24 | MW | Passive convention (`+` load, `-` gen); `0.0` if de-energized |
| `bus_q_mvar` | `list<float64>` | 24 | Mvar | Passive convention (`+` absorb, `-` inject); `0.0` if de-energized |
| `branch_in_service` | `list<bool>` | 38 | bool | `True` if energized and online at start of stage |
| `branch_p_from_mw` | `list<float64>` | 38 | MW | Directional (`+` = `from` -> `to`); `0.0` if offline |
| `branch_q_from_mvar` | `list<float64>` | 38 | Mvar | Directional (`+` = `from` -> `to`); `0.0` if offline |
| `branch_loading_pct` | `list<float64>` | 38 | % | Non-negative; `0.0` if offline |
| `stage_trip_branch_ids` | `list<int64>` | `0 .. k` | ID (`0..37`) | Branch(es) tripped *from* this stage's state (`[]` if none) |
| `stage_collapsed` | `bool` | scalar | bool | `True` if any load-bearing island collapsed at this stage |

> **Autoregressive Leakage Rule:** When `stage_collapsed == True` at stage $s$, the zeroed buses in row `(sample_id, s)` reflect the *outcome* of collapse. Do not feed `(sample_id, s)` as an input to predict collapse at stage $s$; treat `stage_collapsed` as the terminal target predicted from stage $s - 1$.

### 5.5 `splits.parquet` (Leak-Free Evaluation Splits — ML Loader)

**Primary key:** `sample_id` (aligned 1:1 with `sequences.parquet`).

| Column | Arrow Type | Allowed Values | Description |
| :--- | :--- | :--- | :--- |
| `sample_id` | `int64` | `0 .. M-1` | Primary key |
| `snapshot_id` | `int64` | Foreign key | Links to `states.parquet` |
| `temporal_split` | `string` | `"train"`, `"val"`, `"test"`, `"buffer_drop"` | Seasonal contiguous blocks with 24h boundary buffer dropped |
| `contingency_split` | `string` | `"train"`, `"val"`, `"test"` | Disjoint partition over unique `init_branch_ids` sets |
| `strict_combined_split` | `string` | `"train"`, `"val"`, `"test"`, `"ignore"` | Assigned only when both `temporal_split` and `contingency_split` match |

### 5.6 `audit.parquet` (Simulator Diagnostics — Excluded from ML Features)

**Primary key:** `sample_id` (aligned 1:1 with `sequences.parquet`). Never expose to ML training inputs.

| Column | Arrow Type | Unit | Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `sample_id`, `snapshot_id` | `int64` | — | keys | Join keys |
| `pf_calls` | `int64` | count | `>= 0` | Total AC-PF calls across all stages and islands |
| `nr_auto_calls` | `int64` | count | `>= 0` | Calls attempted with Newton-Raphson (`init="auto"`) |
| `nr_flat_calls` | `int64` | count | `>= 0` | Fallback calls attempted with flat-start NR |
| `iwamoto_calls` | `int64` | count | `>= 0` | Fallback calls attempted with optimal-multiplier Iwamoto NR |
| `shed_tripped_mw` | `float64` | MW | `>= 0` | Load lost in isolated islands with no active generation |
| `shed_ufls_mw` | `float64` | MW | `>= 0` | Load shed by proportional under-frequency control |
| `shed_uvls_mw` | `float64` | MW | `>= 0` | Load shed by local iterative under-voltage control |
| `shed_collapse_mw` | `float64` | MW | `>= 0` | Remaining island load lost upon `VOLTAGE_COLLAPSE` |
| `total_load_mw` | `float64` | MW | `>= 0` | Pre-contingency system active load |
| `dns_ratio` | `float64` | ratio | `0.0 .. 1.0` | Total shed MW divided by `total_load_mw` |
| `num_islands_final` | `int64` | count | `>= 0` | Surviving energized islands at termination |

---

## 6. End-to-End Attribute Lineage (PowerGraph -> Input -> Output)

| Original PowerGraph Field | Converter Transform (`convert_powergraph.py`) | Simulator Input Column | Generated Dataset Output Columns |
| :--- | :--- | :--- | :--- |
| `XOPF[:, b, 0]` (`-Pd`, MW) | Negate (`max(-val, 0)`), extract 17 load buses | `load_p_mw` (`+` MW) | `states.total_load_mw`, `+Pd` in `bus_p_mw`, governs UFLS / UVLS / DNS |
| `XOPF[:, b, 1]` (`-Qd`, Mvar) | Negate (`-val`), extract 17 load buses | `load_q_mvar` (`+` Mvar) | `+Qd` in `bus_q_mvar`, scaled at constant PF during UFLS / UVLS |
| `YPOLAROPF[:, b, 0]` (`Pg`, MW) | Distribute across co-located `net.gen` (+ `ext_grid` on Bus 13) within `[Pmin, Pmax]` | `gen_p_mw` (`+` MW) | `-Pg` in `bus_p_mw`, sets reserve headroom for UFLS & over-freq gen trip |
| `YPOLAROPF[:, b, 1]` (`Qg`, Mvar) | Not injected directly (re-solved by AC-PF with `enforce_q_lims=True`) | — | Recomputed into `bus_q_mvar` (`-Qg` contribution) respecting `[Qmin, Qmax]` |
| `YPOLAROPF[:, b, 2]` (`Vm`, p.u.) | Extract on PV (`gen_buses`) and Slack Bus 13 (`eg_buses`) | `gen_vm_pu`, `ext_grid_vm_pu` | Enforced at PV/Slack buses; PQ bus voltages recomputed in `bus_vm_pu` |
| `YPOLAROPF[:, b, 3]` (`Va`, deg) | Validation check only (`max |Va err|`) | — | Recomputed in `bus_va_deg` (`0 deg` at island slack) |
| `System.m` `mpc.branch` (38 rows) | Loaded via `case24_ieee_rts`, indexed `0..37` | `topology.json` | `branch_p_from_mw`, `branch_q_from_mvar`, `branch_loading_pct`, `init_branch_ids`, `trip_branch_ids` |

---

## 7. Table Join Guide & Validation Checklist

### Standard ML Data Loading
1. Load `topology.json` once for static graph edges (`from_bus`, `to_bus`, `rate_a_mva`).
2. Join `sequences.parquet` and `splits.parquet` on `sample_id` and filter by `temporal_split`, `contingency_split`, or `strict_combined_split`.
3. Look up pre-contingency node and edge features in `states.parquet` on `snapshot_id`.
4. *(Autoregressive models only)* Join `step_states.parquet` on `sample_id`, ordered ascending by `stage`.
5. *(Evaluation only)* Join `audit.parquet` on `sample_id` to stratify errors by `dns_ratio`, `num_islands_final`, or solver escalation.

### Pre-Generation Sanity Checks
* **Base-case filter tolerance (`config.yaml`):** Set `v_min_pu: 0.949` and `v_max_pu: 1.051` so OPF operating points sitting on the `1.05` p.u. bound (e.g., Buses 10 and 21) are not dropped due to floating-point rounding.
* **Converter accuracy (`convert_powergraph.py`):** Expect `20/20` validation snapshots converged with `max |Vm err| < 0.001 p.u.` and `max |Va err| < 0.1 deg`.
* **Bus 14 synchronous condenser (`bus_id = 13`):** Verify `max_p_mw == 0.0` and `slack_weight == 0.0` so it never acts as an active-power slack bus in separated islands.
