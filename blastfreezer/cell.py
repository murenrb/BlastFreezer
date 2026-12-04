"""Blast cell: a Cartesian grid of pallet positions with series airflow.

Axes: depth (front -> back), width (left -> right), height (bottom -> top).
Air enters one face and leaves the opposite face, moving in straight lines.
A "lane" is one line of pallets along the flow; each lane's pallets are
solved in flow order, with each pallet's air-out becoming the next pallet's
air-in within the same time step.

With even distribution and a constant inlet temperature, every lane is
identical, so the cell holds one representative Lane with a multiplicity of
n_lanes. Uneven distribution later just means several Lanes with their own
flows.

Supply air comes from the coil / refrigeration balance (refrigeration.py),
re-solved every time step. With the boost coil running, its airflow is added to
every lane and its outlet mixes with the main coil's; when it switches off the
lanes drop back to the main airflow. Liquid subcooling (LSC) adds capacity to the
main coil's refrigeration system until it switches off; it changes no airflow.

Several cells can share the refrigeration (Plant): every cell has its own lanes,
coils and fans, loaded at its own start time; the main and boost compressors are
shared, each at one suction SST for all of its coils.

Spacers: if the flow runs along the spacer channels, the surface HTC is used
as given. If it runs across them (vertical flow, or horizontal flow across
one-way channels), the HTC is reduced by `spacer_htc_reduction`:
h = htc * (1 - reduction).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Scenario
from .pallet import Pallet, air_density
from .refrigeration import (Balance, Coil, CoilUnit, Compressor, PlantBalance, PlantCell, RefSystem,
                            Subcooler, solve_plant)

# face -> (axis, axis label)
FACE_AXIS = {"bottom": "height", "top": "height", "front": "depth", "back": "depth",
             "left": "width", "right": "width"}
OPPOSITE = {"bottom": "top", "top": "bottom", "front": "back", "back": "front",
            "left": "right", "right": "left"}


@dataclass(frozen=True)
class AirPath:
    axis: str                  # depth | width | height
    inlet: str
    outlet: str
    n_series: int              # pallets in each lane
    n_lanes: int
    spacer_alignment: str      # "no spacers" | "along channels" | "across channels"
    h: float                   # W/m^2-K applied to each pallet
    flow_total: float          # m^3/s at inlet temperature
    m_dot_total: float         # kg/s
    m_dot_lane: float          # kg/s


def air_path(s: Scenario) -> AirPath:
    c, ld, a = s.cell, s.load, s.air
    axis = FACE_AXIS[c.inlet_face]
    n = {"depth": c.n_deep, "width": c.n_wide, "height": c.n_high}
    n_series = n[axis]
    n_lanes = c.n_pallets // n_series

    if not (ld.use_spacers and ld.n_spacers > 0):
        alignment, h = "no spacers", a.htc
    elif axis != "height" and ld.spacer_channels in ("both", axis):
        alignment, h = "along channels", a.htc
    else:
        alignment = "across channels"
        h = a.htc * (1.0 - a.spacer_htc_reduction)

    flow_total = s.cooling.airflow
    m_dot_total = air_density(s.cooling.T_air_reference) * flow_total
    return AirPath(axis, c.inlet_face, OPPOSITE[c.inlet_face], n_series, n_lanes, alignment, h,
                   flow_total, m_dot_total, m_dot_total / n_lanes)


class Lane:
    """Pallets in series along the airflow, solved in flow order."""

    def __init__(self, s: Scenario, path: AirPath, multiplicity: int):
        self.m_dot = path.m_dot_lane
        self.h = path.h
        self.multiplicity = multiplicity
        self.pallets = [Pallet(s, name=f"P{i + 1}", m_dot=self.m_dot, h=self.h)
                        for i in range(path.n_series)]
        self.T_in = s.cooling.T_air_reference
        self.T_out = self.T_in
        self.update_air()

    def linear_return(self) -> tuple[float, float]:
        """(a, b) with lane outlet T_out = a + b * T_in for the current pallet states.

        Each pallet: Q = G (T_N - T_in), T_out = T_in + Q / C  ->  T_out = alpha T_in + beta.
        """
        a, b = 0.0, 1.0
        C = self.m_dot * self.pallets[0].s.air.cp
        for p in self.pallets:
            G, T_N = p.surface_coupling()
            alpha, beta = 1.0 - G / C, G * T_N / C
            a, b = alpha * a + beta, alpha * b
        return a, b

    def set_flow(self, m_dot: float):
        """Change the lane mass flow (boost on/off) and refresh every pallet's air side."""
        self.m_dot = m_dot
        self.update_air()

    def update_air(self):
        """Propagate inlet air through the lane using the current pallet states (no stepping)."""
        T = self.T_in
        for p in self.pallets:
            p.set_air(T, self.m_dot, self.h)
            T = p.T_air_out
        self.T_out = T

    def step(self, dt: float) -> float:
        T, Q = self.T_in, 0.0
        for p in self.pallets:
            p.set_air(T, self.m_dot, self.h)
            Q += p.step(dt)
            T = p.T_air_out_step
        self.T_out = T
        return Q


class BlastCell:
    """One blast cell: its pallet lanes and its own main coil (and boost coil) with fans.

    It is loaded at t_start (product at the load-in temperature); before that it is empty and off. It can
    be reloaded (fresh product, instantly). Its boost coil switches off per s.boost.off_mode, timed from
    this cell's own load-in, and comes back on at a reload.
    """

    def __init__(self, s: Scenario, path: AirPath, t_start: float, m_main: float, m_boost: float,
                 boost: bool, name: str):
        self.s, self.name, self.t_start = s, name, t_start
        self.path = path
        self.lanes = [Lane(s, path, multiplicity=path.n_lanes)]
        self.m_main, self.m_boost = m_main, m_boost
        self.started = False
        self.boost_enabled = boost
        self.boost_on = boost
        self.t_boost_off = None                   # s, plant time when its boost switched off
        self.balance: Balance | None = None
        self.Q = 0.0                              # W, pallet load of the last step
        self._apply_flow()

    @property
    def m_dot_total(self) -> float:
        return self.m_main + (self.m_boost if self.boost_on else 0.0)

    @property
    def C_air(self) -> float:
        return self.m_dot_total * self.s.air.cp

    def _apply_flow(self):
        for l in self.lanes:
            l.set_flow(self.m_dot_total / self.path.n_lanes)

    def reload(self, t: float):
        """Instant reload at plant time t: fresh product at the load-in temperature, boost back on."""
        self.lanes = [Lane(self.s, self.path, multiplicity=self.path.n_lanes)]
        self.t_start, self.started = t, True
        self.boost_on, self.t_boost_off = self.boost_enabled, None
        self.Q = 0.0
        self._apply_flow()

    def update(self, t: float):
        """Load the cell at its start time; switch its boost off once due (time since its own load-in)."""
        if not self.started and t >= self.t_start - 1e-6:
            self.started = True
        if self.started and self.boost_on and _shutoff_due(self.s.boost, t - self.t_start, self.T_core_warmest):
            self.boost_on = False
            self.t_boost_off = t
            self._apply_flow()

    def linear_return(self) -> tuple[float, float]:
        """Mixed cell return air T_r = a + b * T_supply."""
        w = sum(l.multiplicity * l.m_dot for l in self.lanes)
        a = b = 0.0
        for l in self.lanes:
            la, lb = l.linear_return()
            a += l.multiplicity * l.m_dot * la / w
            b += l.multiplicity * l.m_dot * lb / w
        return a, b

    def set_supply(self, T_s: float, propagate: bool = False):
        for l in self.lanes:
            l.T_in = T_s
            if propagate:
                l.update_air()

    def step(self, dt: float) -> float:
        self.Q = sum(l.multiplicity * l.step(dt) for l in self.lanes)
        return self.Q

    @property
    def pallets(self):
        return [p for l in self.lanes for p in l.pallets]

    @property
    def T_core_warmest(self) -> float:
        return max(p.T_core for p in self.pallets)

    @property
    def dt_stable(self) -> float:
        return min(p.dt_stable for p in self.pallets)

    @property
    def T_air_out(self) -> float:
        w = sum(l.multiplicity * l.m_dot for l in self.lanes)
        return sum(l.multiplicity * l.m_dot * l.T_out for l in self.lanes) / w

    @property
    def all_frozen(self) -> bool:
        return all(p.t_frozen is not None for p in self.pallets)


def _shutoff_due(o, t_since_start: float, T_core_warmest: float) -> bool:
    """o: Boost or LSC inputs (off_mode, off_time_h, off_core_T)."""
    return (o.off_mode == "time" and t_since_start >= o.off_time_h * 3600.0 - 1e-6) or \
        (o.off_mode == "core" and T_core_warmest <= o.off_core_T)


class Plant:
    """Blast cells on shared refrigeration: the main cell (shown, loaded at 0 h) and the other cells on
    the same compressors, each loaded at its own start time (s.cooling.n_cells cells; starts in hours
    from the main cell's load-in, default all at 0).

    Warm-up (needs_warmup: cells not all loaded together): every other cell reloads instantly whenever it
    is frozen (worst case for the compressor). After the main cell's first blast, reload_main() reloads it
    too; that moment (t0) is the zero of the reported blast, when the others are mid-blast.

    Each step, with every cell's pallet states frozen, each cell's return air is linear in its supply
    air; all running cells' coils are balanced against the shared main compressor (and the shared boost
    compressor) at one suction SST each (refrigeration.solve_plant); then every running cell is stepped.

    boost=True gives every cell its boost coil (s.boost) on one shared boost compressor; lsc=True puts the
    liquid subcooling (s.lsc) on the main compressor. LSC switches off per s.lsc.off_mode, timed from the
    main cell's load-in (back on when the main cell reloads).
    """

    def __init__(self, s: Scenario, boost: bool = False, lsc: bool = False, starts_h=None):
        self.s = s
        self.path = air_path(s)
        c = s.cooling
        n = max(1, int(c.n_cells))
        starts_h = [0.0] * n if starts_h is None else list(starts_h)
        if len(starts_h) != n or starts_h[0] != 0.0:
            raise ValueError("Need one start time per cell, the main cell's at 0 h.")
        self.starts_h = starts_h
        self.needs_warmup = len(set(starts_h)) > 1
        self.t = 0.0
        self.t0 = 0.0                                 # s, zero of the reported blast (main cell's last load-in)
        self.fixed = c.fixed_supply_T is not None
        self.m_main = self.path.m_dot_total
        self.boost_enabled = boost and not self.fixed
        self.m_boost = air_density(s.boost.T_air_reference) * s.boost.airflow if self.boost_enabled else 0.0
        self.lsc_enabled = lsc and not self.fixed
        self.lsc_on = self.lsc_enabled
        self.t_lsc_off = None                         # s, when LSC switched off
        if not self.fixed:
            self.coil = Coil(c.coil_Q_design, c.coil_T_supply_design, c.coil_T_return_design, c.coil_SST_design)
            self.ref = RefSystem(c.ref_Q_design, c.ref_SST_design, c.refrigerant, c.T_liquid_feed, c.ref_T_feed_design)
            self.main_unit = CoilUnit(self.coil, self.ref, self.m_main * s.air.cp, c.fan_power, c.SST_max, "main",
                                      T_set=c.T_supply_setpoint)
            self.main_comp = Compressor(self.ref, c.SST_max, None, "main")
            if self.lsc_enabled:
                self.main_comp_lsc = Compressor(self.ref, c.SST_max, Subcooler(s.lsc.T_target, s.lsc.P_max), "main")
        if self.boost_enabled:
            b = s.boost
            self.boost_coil = Coil(b.coil_Q_design, b.coil_T_supply_design, b.coil_T_return_design,
                                   b.coil_SST_design)
            self.boost_ref = RefSystem(b.ref_Q_design, b.ref_SST_design, b.refrigerant, b.T_liquid_feed,
                                       b.ref_T_feed_design)
            self.boost_unit = CoilUnit(self.boost_coil, self.boost_ref, self.m_boost * s.air.cp, b.fan_power,
                                       b.SST_max, "boost", T_set=b.T_supply_setpoint)
            self.boost_comp = Compressor(self.boost_ref, b.SST_max, None, "boost")
        self.cells = [BlastCell(s, self.path, h * 3600.0, self.m_main, self.m_boost, self.boost_enabled,
                                f"C{k + 1}") for k, h in enumerate(starts_h)]
        self.main = self.cells[0]
        self._S = None
        self._update()
        self.plant = self._solve()
        for cell in self.running:
            cell.set_supply(cell.balance.T_supply, propagate=True)
            cell.Q = cell.balance.Q - cell.balance.Q_fan

    # ---- schedule -----------------------------------------------------------
    @property
    def running(self) -> list[BlastCell]:
        return [c for c in self.cells if c.started]

    def _update(self):
        for cell in self.cells:
            cell.update(self.t)
        for cell in self.cells[1:]:                   # the other cells reload as soon as they are frozen
            if cell.started and cell.all_frozen:
                cell.reload(self.t)
        if self.lsc_on and _shutoff_due(self.s.lsc, self.t - self.main.t_start, self.main.T_core_warmest):
            self.lsc_on = False
            self.t_lsc_off = self.t

    def reload_main(self):
        """Reload the main cell now; this becomes the zero of the reported blast."""
        self.main.reload(self.t)
        self.t0 = self.t
        self.lsc_on, self.t_lsc_off = self.lsc_enabled, None
        self._update()
        self.plant = self._solve()
        self.main.set_supply(self.main.balance.T_supply, propagate=True)
        self.main.Q = self.main.balance.Q - self.main.balance.Q_fan

    def phase_h(self) -> list[float]:
        """Hours since each cell's last load-in (main cell first), at the current time."""
        return [(self.t - c.t_start) / 3600.0 for c in self.cells]

    # ---- balance ------------------------------------------------------------
    def _solve(self) -> PlantBalance:
        run = self.running
        if self.fixed:
            Ts = self.s.cooling.fixed_supply_T
            for cell in run:
                a, b = cell.linear_return()
                Tr = a + b * Ts
                cell.balance = Balance(float("nan"), Ts, Tr, cell.C_air * (Tr - Ts), "fixed supply", Ts, 0.0)
            return PlantBalance(tuple(c.balance for c in run), ())
        comps = [self.main_comp_lsc if self.lsc_on else self.main_comp] + \
            ([self.boost_comp] if self.boost_enabled else [])
        pcells = []
        for cell in run:
            a, b = cell.linear_return()
            units, groups = [self.main_unit], [0]
            if cell.boost_on:
                units.append(self.boost_unit)
                groups.append(1)
            pcells.append(PlantCell(a, b, units, groups))
        T_guess = [c.balance.T_return if c.balance is not None else None for c in run]
        T_guess = None if any(x is None for x in T_guess) else T_guess
        pb = solve_plant(pcells, comps, S_guess=self._S, T_guess=T_guess)
        self._S = [st.SST if st is not None else None for st in pb.compressors]
        for cell, bal in zip(run, pb.cells):
            cell.balance = bal
        return pb

    def step(self, dt: float) -> float:
        self._update()
        self.plant = self._solve()
        for cell in self.running:
            cell.set_supply(cell.balance.T_supply)
            cell.step(dt)
        self.t += dt
        return self.main.Q

    # ---- plant totals -------------------------------------------------------
    def compressor(self, name: str):
        """CompressorState of "main" or "boost" in the last balance (None if not running)."""
        for st in self.plant.compressors:
            if st is not None and st.name == name:
                return st
        return None

    # ---- the main cell (shown) ----------------------------------------------
    @property
    def lanes(self):
        return self.main.lanes

    @property
    def balance(self) -> Balance:
        return self.main.balance

    @property
    def Q(self) -> float:
        return self.main.Q

    @property
    def C_air(self) -> float:
        return self.main.C_air

    @property
    def m_dot_total(self) -> float:
        return self.main.m_dot_total

    @property
    def boost_on(self) -> bool:
        return self.main.boost_on

    @property
    def t_boost_off(self):
        return self.main.t_boost_off

    @property
    def pallets(self):
        return self.main.pallets

    @property
    def T_core_warmest(self) -> float:
        return self.main.T_core_warmest

    @property
    def dt_stable(self) -> float:
        return min(c.dt_stable for c in self.cells)

    @property
    def T_supply(self) -> float:
        return self.main.balance.T_supply

    @property
    def T_air_out(self) -> float:
        return self.main.T_air_out

    @property
    def all_frozen(self) -> bool:
        return self.main.all_frozen
