"""Run a blast: step the cell until every pallet core reaches the target."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cell import Plant
from .config import Scenario

CELL_COLUMNS = ["time_h", "T_supply", "T_return", "Q_cell_kW", "Q_coil_kW", "Q_main_kW", "Q_boost_kW", "Q_lsc_kW",
                "fan_kW", "fan_main_kW", "fan_boost_kW", "lsc_on", "x_flash", "x_flash_boost",
                "SST", "SST_boost", "T_coil_out", "T_boost_out", "T_main_supply", "T_boost_supply", "flow_m3s", "boost_on", "limit", "limit_boost",
                "T_core_warmest", "n_frozen_positions",
                "T_evap_main", "n_cells_running", "plant_Q_coil_kW", "plant_Q_main_kW", "plant_Q_boost_kW",
                "plant_fan_kW", "plant_fan_boost_kW", "main_comp_cap_kW"]
PALLET_COLUMNS = ["time_h", "position", "T_core", "T_surface", "T_mean", "T_air_in", "T_air_out",
                  "Q_kW", "frozen_fraction", "front_depth_mm"]


@dataclass
class Result:
    cell: pd.DataFrame            # cell totals vs time
    pallets: pd.DataFrame         # long format: one row per (time, series position)
    profiles: dict                # position -> DataFrame(index time_h, columns distance from core [mm])
    freeze_times_h: list          # per series position (None if not reached)
    info: dict


def simulate(s: Scenario, boost: bool = False, lsc: bool = False, starts_h=None,
             progress: Callable[[float], None] | None = None) -> Result:
    """One blast of the main cell, with the other s.cooling.n_cells - 1 cells on the same compressors first
    loaded at starts_h (hours, main cell first at 0; default all at 0). If the starts differ, the main
    cell's first blast is a warm-up: every other cell reloads instantly when frozen, then the main cell
    reloads and its second blast is reported from 0 h (warm-up data dropped), the others mid-blast.
    It ends when the main cell is frozen. Cell results are the main cell's; plant_* columns sum every
    cell on the compressors. boost=True gives every cell its boost coil (s.boost, one shared boost
    compressor); lsc=True adds the liquid subcooling from s.lsc to the main compressor.
    progress(fraction 0..1): rough progress, from the main cell's warmest core between load-in and target
    temperature (the warm-up blast, if any, is the first half)."""
    cell = Plant(s, boost=boost, lsc=lsc, starts_h=starts_h)
    lane = cell.lanes[0]
    dt = min(s.sim.dt_max, cell.dt_stable)
    t_max = s.sim.t_max_hours * 3600.0
    every = max(1, int(round(s.sim.record_every_s / dt)))
    x_mm = np.round(lane.pallets[0].grid.x_centers * 1000.0, 2)

    cell_rows, pal_rows = [], []
    prof = {i + 1: [] for i in range(len(lane.pallets))}
    times = []

    # warm-up: one blast of the main cell with the others staggered (each reloading as it finishes), then
    # the main cell reloads; the reported blast starts there, with the other cells mid-blast
    warmup_h = None
    n_cycles = 2 if cell.needs_warmup else 1
    T0, Tt = s.sim.T_start, s.sim.T_target
    last = [-1]

    def tick(cycle: int):
        if progress is None:
            return
        f = (cycle + min(max((T0 - cell.T_core_warmest) / (T0 - Tt), 0.0), 1.0)) / n_cycles if T0 > Tt else 0.0
        if int(f * 200) != last[0]:                 # at most 200 updates per run
            last[0] = int(f * 200)
            progress(min(f, 1.0))

    if cell.needs_warmup:
        k = 0
        while cell.t < t_max and not cell.all_frozen:
            cell.step(dt)
            k += 1
            if k % 50 == 0:
                tick(0)
        warmup_h = cell.t / 3600.0
        cell.reload_main()
    phases_h = cell.phase_h()
    lane = cell.lanes[0]                  # the main cell's (fresh after a warm-up reload)

    def record(initial=False):
        th = (cell.t - cell.t0) / 3600.0
        times.append(th)
        n_frozen = sum(p.t_frozen is not None for p in lane.pallets)
        bal = cell.balance        # balance used for the step just taken (T_supply = mixed supply air)
        units = {c.name: c for c in bal.coils}
        main, bst = units.get("main"), units.get("boost")
        nan = float("nan")
        flow = sum(c.C_air for c in bal.coils) / s.air.cp if bal.coils else cell.m_dot_total
        cell_rows.append((th, bal.T_supply, cell.T_air_out, cell.Q / 1000.0, bal.Q / 1000.0,
                          (main.Q if main else bal.Q) / 1000.0, (bst.Q if bst else 0.0) / 1000.0,
                          (main.Q_lsc if main else 0.0) / 1000.0,
                          bal.Q_fan / 1000.0, (main.Q_fan if main else 0.0) / 1000.0,
                          (bst.Q_fan if bst else 0.0) / 1000.0, cell.lsc_on, main.x_flash if main else nan,
                          bst.x_flash if bst else nan, bal.SST, bst.SST if bst else nan, bal.T_coil_out,
                          bst.T_out if bst else nan, main.T_supply if main else bal.T_supply,
                          bst.T_supply if bst else nan, flow * s.cooling.airflow / cell.m_main,
                          bst is not None, bal.limited, bst.limited if bst else "",
                          cell.T_core_warmest, n_frozen, main.T_evap if main else nan, len(cell.running),
                          *_plant_totals(cell), _main_capacity_kW(cell)))
        for i, p in enumerate(lane.pallets):
            Q = p.Q_now if initial else p.Q
            T_out = p.T_air_out if initial else p.T_air_out_step
            pal_rows.append((th, i + 1, p.T_core, p.T_surface, p.T_mean, p.T_air_in, T_out,
                             Q / 1000.0, p.frozen_fraction, p.front_depth * 1000.0))
            prof[i + 1].append(p.T_nodes.copy())

    record(initial=True)
    i = 0
    while cell.t - cell.t0 < t_max and not cell.all_frozen:
        cell.step(dt)
        if i % 50 == 0:
            tick(n_cycles - 1)
        i += 1
        if i % every == 0 or cell.all_frozen:
            record()

    profiles = {k: pd.DataFrame(np.array(v), index=pd.Index(times, name="time_h"), columns=x_mm)
                for k, v in prof.items()}
    p0, path, m = lane.pallets[0], cell.path, lane.pallets[0].mat
    info = {
        # geometry & material (identical for every pallet)
        "geometry_note": p0.body.note, "shape": p0.body.shape, "R_mm": p0.body.R * 1000.0,
        "n_layers": p0.body.n_layers, "area_m2": p0.body.area_pallet,
        "envelope_volume_m3": p0.body.volume_pallet, "rho_bulk": m.rho_bulk,
        "phi_product": m.phi_product, "phi_void": m.phi_void, "phi_wall": m.phi_wall,
        "phi_gap": m.phi_gap, "R_surface": m.R_surface,
        "k_eff_unfrozen": m.k_unfrozen, "k_eff_frozen": m.k_frozen, "L_vol": m.L_vol,
        # air path
        "flow_axis": path.axis, "inlet": path.inlet, "outlet": path.outlet,
        "n_series": path.n_series, "n_lanes": path.n_lanes, "n_pallets": s.cell.n_pallets,
        "spacer_alignment": path.spacer_alignment, "h": path.h, "h_eff": p0.h_eff,
        "NTU": p0.NTU, "eps": p0.eps, "flow_total_m3s": path.flow_total,
        "m_dot_total": path.m_dot_total, "m_dot_lane": path.m_dot_lane,
        "flow_lane_m3s": path.flow_total / path.n_lanes,
        # cooling
        **_cooling_info(cell, s),
        # boost
        "boost": cell.boost_enabled,
        "n_cells": len(cell.cells), "starts_h": list(cell.starts_h),
        "warmup_h": warmup_h,             # main cell's first (warm-up) blast; None without a warm-up
        "phase_h": phases_h,              # hours into its blast of each cell at the reported 0 h
        "boost_off_h": None if cell.t_boost_off is None else (cell.t_boost_off - cell.t0) / 3600.0,
        "lsc": cell.lsc_enabled,
        "lsc_off_h": None if cell.t_lsc_off is None else (cell.t_lsc_off - cell.t0) / 3600.0,
        # numerics
        "dt_s": dt, "dt_stable_s": cell.dt_stable, "n_steps": i, "n_nodes": p0.grid.n,
        "dx_mm": p0.grid.dx * 1000.0,
        "energy_removed_kWh": sum(p.E_removed for p in lane.pallets) * path.n_lanes / 3.6e6,
        "energy_balance_error": max(abs(p.energy_balance_error) for p in lane.pallets),
    }
    freeze = [None if p.t_frozen is None else p.t_frozen / 3600.0 for p in lane.pallets]
    return Result(pd.DataFrame(cell_rows, columns=CELL_COLUMNS),
                  pd.DataFrame(pal_rows, columns=PALLET_COLUMNS), profiles, freeze, info)


def _main_capacity_kW(plant: Plant) -> float:
    """Main compressor at full flow at its current suction SST (no LSC), kW."""
    st = None if plant.fixed else plant.compressor("main")
    return float("nan") if st is None else plant.main_comp.Q_ref(st.SST) / 1000.0


def _plant_totals(plant: Plant) -> tuple:
    """kW over every running cell: coil load, main coils, boost coils, all fans, boost fans."""
    tot = np.zeros(5)
    for c in plant.running:
        for u in c.balance.coils:
            tot += (u.Q, u.Q if u.name == "main" else 0.0, u.Q if u.name == "boost" else 0.0, u.Q_fan,
                    u.Q_fan if u.name == "boost" else 0.0)
        if not c.balance.coils:
            tot[0] += c.balance.Q
    return tuple(tot / 1000.0)


def _cooling_info(cell: Plant, s: Scenario) -> dict:
    if cell.fixed:
        return {"cooling_mode": "fixed supply"}
    from .refrigeration import design_return_balance
    coil, ref = cell.coil, cell.ref
    from .pallet import air_density
    bal = design_return_balance(coil, ref, cell.main_unit.C_air)
    return {
        "cooling_mode": "coil",
        "coil_UA_W_K": coil.UA, "coil_LMTD": coil.LMTD,
        "coil_design_flow_m3s": coil.design_C_air / s.air.cp / air_density(coil.T_supply_design),
        "coil_eps": coil.effectiveness(cell.main_unit.C_air),
        "ref_displacement_m3s": ref.displacement,
        "ref_flash_design": float(ref.flash_quality(ref.SST_design)),
        "ref_capacity_at_coil_SST_kW": float(ref.capacity(coil.SST_design)) / 1000.0,
        "design_return_SST": bal.SST, "design_return_T_supply": bal.T_supply,
        "design_return_Q_kW": bal.Q / 1000.0,
        **({"boost_UA_W_K": cell.boost_coil.UA, "boost_LMTD": cell.boost_coil.LMTD,
            "boost_eps": cell.boost_unit.eps, "boost_displacement_m3s": cell.boost_ref.displacement,
            "boost_flash_design": float(cell.boost_ref.flash_quality(cell.boost_ref.SST_design))}
           if cell.boost_enabled else {}),
    }


def _average_kW(C: pd.DataFrame, col: str) -> float:
    """Time average over the whole run (load-in to the last record), trapezoidal in time."""
    t = C["time_h"].to_numpy(float)
    return float(np.trapezoid(C[col].to_numpy(float), t) / t[-1]) if t[-1] > 0 else float(C[col].iloc[0])


def summarize(r: Result, s: Scenario) -> dict:
    """Freeze times and loads. The run stops when the warmest pallet reaches the target, so averages
    cover the whole blast; boost averages include the time after it shuts off (at zero)."""
    ft = r.freeze_times_h
    done = [t for t in ft if t is not None]
    C = r.cell
    return {
        "all_frozen": len(done) == len(ft),
        "cell_freeze_time_h": max(done) if len(done) == len(ft) else None,
        "first_freeze_time_h": min(done) if done else None,
        "peak_cell_kW": float(r.cell["Q_cell_kW"].max()),
        "peak_coil_kW": float(r.cell["Q_coil_kW"].max()),
        "fan_kW": float(r.cell["fan_kW"].iloc[-1]),
        "energy_removed_kWh": r.info["energy_removed_kWh"],
        "sim_end_h": float(r.cell["time_h"].iloc[-1]),
        "boost_off_h": r.info.get("boost_off_h"),
        "peak_boost_kW": float(r.cell["Q_boost_kW"].max()),
        "peak_main_kW": float(C["Q_main_kW"].max()),
        "avg_coil_kW": _average_kW(C, "Q_coil_kW"),
        "avg_main_kW": _average_kW(C, "Q_main_kW"),
        "avg_boost_kW": _average_kW(C, "Q_boost_kW"),
        "lsc_off_h": r.info.get("lsc_off_h"),
        "avg_lsc_kW": _average_kW(C, "Q_lsc_kW"),
        "peak_lsc_kW": float(C["Q_lsc_kW"].max()),
        "lsc_energy_kWh": float(np.trapezoid(C["Q_lsc_kW"].to_numpy(float), C["time_h"].to_numpy(float))),
        # every cell on the compressors (= the main cell's values for one cell per compressor)
        "avg_plant_kW": _average_kW(C, "plant_Q_coil_kW"),
        "peak_plant_kW": float(C["plant_Q_coil_kW"].max()),
        "avg_plant_boost_kW": _average_kW(C, "plant_Q_boost_kW"),
        "peak_plant_boost_kW": float(C["plant_Q_boost_kW"].max()),
    }


def start_times_h(s: Scenario, blast_h: float | None) -> list[float]:
    """Load-in time of each cell on the compressor, main cell first at 0 h. Coincident: all at 0.
    Roughly evenly spaced: every blast_h / n_cells, so the last cell still starts before the main cell
    finishes."""
    n = max(1, int(s.cooling.n_cells))
    if n == 1 or s.cooling.schedule == "coincident" or not blast_h:
        return [0.0] * n
    return [k * blast_h / n for k in range(n)]


def simulate_pair(s: Scenario, progress: Callable[[float, str], None] | None = None) -> tuple[Result, Result]:
    """(without boost, with boost): the same scenario run twice to show what the boost buys. "With boost"
    runs every option that is enabled (boost coil: s.boost.enabled, liquid subcooling: s.lsc.enabled).

    Several cells per compressor, roughly evenly spaced: the spacing comes from one extra run without
    boost with every cell loaded together (its main-cell blast time / n_cells), then both runs use it.

    progress(fraction 0..1, stage): the spacing run takes the first 10 %, the runs without and with
    boost share the rest equally."""
    n = max(1, int(s.cooling.n_cells))
    spacing = n > 1 and s.cooling.schedule != "coincident"
    with_boost = s.boost.enabled or s.lsc.enabled
    start = 0.1 if spacing else 0.0
    span = (1.0 - start) / (2 if with_boost else 1)

    def part(lo: float, hi: float, stage: str):
        if progress is None:
            return None
        return lambda f: progress(lo + (hi - lo) * f, stage)

    if spacing:
        together = simulate(s, progress=part(0.0, start, "Spacing run (all cells loaded together)"))
        sm = summarize(together, s)
        blast_h = sm["cell_freeze_time_h"] or sm["sim_end_h"]
        off = simulate(s, starts_h=start_times_h(s, blast_h),
                       progress=part(start, start + span, "Without boost"))
    else:
        off = simulate(s, progress=part(start, start + span, "Without boost"))
    if not with_boost:
        result = (off, off)
    else:
        result = (off, simulate(s, boost=s.boost.enabled, lsc=s.lsc.enabled, starts_h=off.info["starts_h"],
                                progress=part(start + span, 1.0, "With boost")))
    if progress is not None:
        progress(1.0, "Done")
    return result
