"""Coil and refrigeration system, and the air/refrigerant balance each time step.

Coil
----
The refrigerant side is isothermal at SST, so the coil is a heat exchanger
with C_min = air. UA is backed out of the design point with the LMTD:
    UA = Q_d / LMTD,  LMTD = (dT1 - dT2) / ln(dT1 / dT2),
    dT1 = T_return_d - SST_d,  dT2 = T_supply_d - SST_d.
At any condition:  eps = 1 - exp(-UA / (m_dot cp)),
                   Q_coil = eps * m_dot cp * (T_return - SST).

Refrigeration system
--------------------
Liquid fed at T_feed (saturated liquid, h_feed = h_f(T_feed)) expands at constant
enthalpy to SST. Flash gas quality x = (h_feed - h_f(SST)) / h_fg(SST); the
compressor carries the flash gas too, so the refrigeration effect per kg of
suction gas is h_g(SST) - h_feed. Liquid colder than SST gives x < 0: it first
warms to SST (sensible duty), then boils, and the same formula covers it.
Fixed compressor displacement (volumetric flow at suction), sized from any
rating point (Q_d at SST_d with liquid fed at T_feed_d, e.g. a cut sheet):
    V_dot = Q_d / (rho_g(SST_d) * (h_g(SST_d) - h_f(T_feed_d))).
In the blast, with liquid fed at T_feed:
    m_dot = V_dot * rho_g(SST),  Q_ref = m_dot * (h_g(SST) - h_feed).
Without a feed temperature the liquid arrives saturated at SST (x = 0,
effect h_fg). Properties come from CoolProp, tabulated once per run.

Liquid subcooling (LSC)
-----------------------
An external subcooler cools the feed liquid toward T_LSC, removing up to
P_avail(SST) = min(P_max, m_dot (h_feed - h_f(T_LSC))). It lowers the liquid
enthalpy by P / m_dot, so at the same compressor flow the coil gets
Q_ref + P: LSC power adds one for one to the coil capacity.
It only runs while it helps: the compressor must be limited by its flow (free
balance). If the coil would overshoot its supply setpoint, LSC is trimmed until
the outlet sits at the setpoint with the compressor still at full flow; if the
coil is already held at its setpoint without LSC, or SST is held at SST_max,
LSC is off.

Balance
-------
Within a time step the pallet states are frozen, so each cell's return air is
linear in its supply air: T_r = a + b * T_s (see Lane.linear_return). A cell has
one or more coil units (coil + fans + air setpoint) in parallel: each takes
return air, and their outlets mix into the supply air. Each unit's outlet (after
fan heat) is piecewise linear in return air,
    T_o = min(T_r + d, max(T_set, T_r - eps (T_r - T_evap) + d)),
free (evaporating at suction), throttled to its setpoint, or at zero load; so
the cell's return air comes from a few linear solves.

Coils sit on compressors (main, boost); several cells can share them
(solve_plant). Every coil on a compressor sees one suction SST. For each
compressor: free balance sum(coil loads) = Q_ref(SST) (+ LSC); capped at SST_max
(the plant holds suction, the coils get what they need); if every one of its
coils is throttled, the compressor unloads and SST rises to the warmest suction
that still holds the most demanding coil at its setpoint. A throttled coil's
evaporator is held above suction (like an evaporator pressure regulator).
Compressors couple through return air and are solved in turn until their SSTs
settle. One cell with one coil per compressor is the single-unit case: there a
setpoint hold simply raises SST, and SST_max caps the free balance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.optimize import brentq

REFRIGERANTS = {"NH3": "Ammonia", "CO2": "CO2", "R404A": "R404A", "R134a": "R134a"}
SST_TABLE_MAX = 30.0        # degC, below CO2's critical point
SST_TABLE_STEP = 0.25       # K


@dataclass(frozen=True)
class Coil:
    Q_design: float          # W
    T_supply_design: float   # degC
    T_return_design: float   # degC
    SST_design: float        # degC

    def __post_init__(self):
        if not (self.T_return_design > self.T_supply_design > self.SST_design):
            raise ValueError("Coil design needs return air > supply air > SST.")
        if self.Q_design <= 0:
            raise ValueError("Coil design cooling power must be positive.")

    @property
    def LMTD(self) -> float:
        d1 = self.T_return_design - self.SST_design
        d2 = self.T_supply_design - self.SST_design
        return (d1 - d2) / math.log(d1 / d2)

    @property
    def UA(self) -> float:
        """W/K"""
        return self.Q_design / self.LMTD

    @property
    def design_C_air(self) -> float:
        """Air capacity rate implied by the design point, W/K."""
        return self.Q_design / (self.T_return_design - self.T_supply_design)

    def effectiveness(self, C_air: float) -> float:
        return 1.0 - math.exp(-self.UA / C_air)


@lru_cache(maxsize=16)
def _sat_table(refrigerant: str):
    """(SST grid degC, rho_g kg/m^3, h_g J/kg, h_f J/kg) along saturation, from CoolProp."""
    import CoolProp.CoolProp as CP

    fluid = REFRIGERANTS[refrigerant]
    T_lo = CP.PropsSI("Ttriple", fluid) - 273.15 + 0.5
    T = np.arange(math.ceil(T_lo / SST_TABLE_STEP) * SST_TABLE_STEP, SST_TABLE_MAX + 1e-9, SST_TABLE_STEP)
    Tk = T + 273.15
    rho = np.asarray(CP.PropsSI("D", "T", Tk, "Q", 1, fluid))
    h_g = np.asarray(CP.PropsSI("H", "T", Tk, "Q", 1, fluid))
    h_f = np.asarray(CP.PropsSI("H", "T", Tk, "Q", 0, fluid))
    return T, rho, h_g, h_f


@lru_cache(maxsize=256)
def liquid_enthalpy(refrigerant: str, T: float) -> float:
    """Saturated liquid enthalpy at T [degC], J/kg (feed liquid; pressure effect neglected)."""
    import CoolProp.CoolProp as CP

    fluid = REFRIGERANTS[refrigerant]
    lo, hi = CP.PropsSI("Ttriple", fluid) - 273.15, CP.PropsSI("Tcrit", fluid) - 273.15
    if not (lo + 0.5 <= T <= hi - 1.0):
        raise ValueError(f"Liquid temperature {T:.1f} C outside the {refrigerant} liquid range "
                         f"({lo + 0.5:.1f} to {hi - 1.0:.1f} C).")
    return float(CP.PropsSI("H", "T", T + 273.15, "Q", 0, fluid))


@dataclass(frozen=True)
class RefSystem:
    Q_design: float          # W, refrigeration capacity at design SST
    SST_design: float        # degC
    refrigerant: str
    T_feed: float | None = None   # degC, liquid entering the expansion valve in the blast; None = saturated at SST
    T_feed_design: float | None = None   # degC, liquid feed at the rating point; None = same as T_feed

    def __post_init__(self):
        if self.refrigerant not in REFRIGERANTS:
            raise ValueError(f"Unknown refrigerant {self.refrigerant}")
        T = _sat_table(self.refrigerant)[0]
        if not (T[0] <= self.SST_design <= T[-1]):
            raise ValueError(f"Design SST outside {self.refrigerant} range "
                             f"({T[0]:.1f} to {T[-1]:.1f} C).")
        if self.Q_design <= 0:
            raise ValueError("Refrigeration design power must be positive.")
        for T in (self.T_feed, self.T_feed_design):
            if T is not None:
                liquid_enthalpy(self.refrigerant, T)                # range check

    @property
    def SST_min(self) -> float:
        return float(_sat_table(self.refrigerant)[0][0])

    @property
    def SST_max(self) -> float:
        return float(_sat_table(self.refrigerant)[0][-1])

    def _sat(self, SST):
        T, rho, h_g, h_f = _sat_table(self.refrigerant)
        return np.interp(SST, T, rho), np.interp(SST, T, h_g), np.interp(SST, T, h_f)

    def h_feed(self, SST):
        """Enthalpy of the liquid reaching the expansion valve, J/kg."""
        if self.T_feed is None:
            return self._sat(SST)[2]
        return liquid_enthalpy(self.refrigerant, self.T_feed) + 0.0 * np.asarray(SST, float)

    @cached_property
    def _vc_table(self):
        T, rho, h_g, _ = _sat_table(self.refrigerant)
        return rho * (h_g - self.h_feed(T))

    def volumetric_capacity(self, SST):
        """Refrigeration per m^3 of suction gas, rho_g * (h_g - h_feed), J/m^3 (tabulated, interpolated)."""
        return np.interp(SST, _sat_table(self.refrigerant)[0], self._vc_table)

    def flash_quality(self, SST, h_in=None):
        """Vapor mass fraction right after the expansion valve (< 0: subcooled liquid after expansion)."""
        _, h_g, h_f = self._sat(SST)
        h = self.h_feed(SST) if h_in is None else h_in
        return (h - h_f) / (h_g - h_f)

    @property
    def displacement(self) -> float:
        """Suction volumetric flow, m^3/s, from the rating point."""
        if self.T_feed_design is None:
            return self.Q_design / float(self.volumetric_capacity(self.SST_design))
        rho, h_g, _ = self._sat(self.SST_design)
        return self.Q_design / float(rho * (h_g - liquid_enthalpy(self.refrigerant, self.T_feed_design)))

    def mass_flow(self, SST):
        """Compressor suction mass flow (evaporated + flash gas), kg/s."""
        return self.displacement * self._sat(SST)[0]

    def capacity(self, SST):
        return self.displacement * self.volumetric_capacity(SST)


@dataclass(frozen=True)
class Subcooler:
    """Liquid subcooling of the feed to the expansion valve (heat rejected outside this system)."""
    T_target: float          # degC, liquid leaving the subcooler (at most this cold)
    P_max: float             # W thermal

    def available(self, ref: RefSystem, SST):
        """LSC power the compressor's mass flow can absorb at SST, W (cooling the feed to T_target)."""
        dh = ref.h_feed(SST) - liquid_enthalpy(ref.refrigerant, self.T_target)
        return np.clip(np.minimum(self.P_max, ref.mass_flow(SST) * dh), 0.0, None)


@dataclass(frozen=True)
class CoilState:
    """One coil unit in a balance."""
    name: str
    SST: float               # suction temperature of the compressor this coil is on
    Q: float                 # W, coil load
    T_out: float             # air leaving the coil, before fan heat
    Q_fan: float             # W
    C_air: float             # W/K
    limited: str = ""
    Q_lsc: float = 0.0       # W, liquid subcooling on this coil's compressor (whole compressor)
    x_flash: float = float("nan")   # vapor fraction after the expansion valve (this coil's compressor)
    T_evap: float = float("nan")    # coil evaporating temperature (above SST while throttled to its setpoint)

    @property
    def T_supply(self) -> float:
        """Air leaving this unit, after its fan heat."""
        return self.T_out + self.Q_fan / self.C_air


@dataclass(frozen=True)
class Balance:
    """One cell's air loop."""
    SST: float               # first (main) unit's suction
    T_supply: float          # mixed air entering the pallets (coil outlets + fan heat)
    T_return: float          # air leaving the pallets = entering every coil
    Q: float                 # W, total coil load (= pallet load + fan heat)
    limited: str = ""        # first unit: "" | "SST max" | "supply setpoint" | "SST floor" | "SST ceiling"
    T_coil_out: float = float("nan")   # first unit, before fan heat
    Q_fan: float = 0.0       # W, all units
    coils: tuple = ()        # CoilState per unit


@dataclass(frozen=True)
class CompressorState:
    name: str
    SST: float               # suction, shared by every coil on this compressor
    Q: float                 # W, sum of its coils' loads (= Q_ref at full flow + LSC, or less when unloaded)
    Q_lsc: float             # W
    x_flash: float
    limited: str


class CoilUnit:
    """A coil with its own fans and supply-air setpoint, at a fixed airflow.

    ref / SST_max / lsc describe a refrigeration system of its own; they are only used when the unit gets
    its own compressor (solve_parallel). In a plant the compressor is given separately (Compressor).
    """

    def __init__(self, coil: Coil, ref: RefSystem | None, C_air: float, fan_W: float = 0.0,
                 SST_max: float | None = None, name: str = "main", T_set: float | None = None,
                 lsc: Subcooler | None = None):
        """T_set: lowest allowed air temperature leaving this unit (after its fans); None = no limit."""
        self.name, self.C_air, self.fan_W, self.SST_max, self.T_set = name, C_air, fan_W, SST_max, T_set
        self.ref, self.lsc = ref, lsc
        self.eps = coil.effectiveness(C_air)
        self.d = fan_W / C_air
        self._Tset = -math.inf if T_set is None else T_set

    def T_coil(self, T_r: float, T_evap: float) -> float:
        """Air leaving the coil, before fan heat."""
        return T_r - self.eps * (T_r - T_evap)

    def piece(self, T_r: float, S: float) -> tuple[float, float, int]:
        """Outlet after fan heat, T_o = slope * T_r + intercept, at suction S, and the regime:
        0 free (evaporating at S), 1 throttled to the setpoint, 2 zero load (never heats the air).
        T_o = min(T_r + d, max(T_set, T_r - eps (T_r - S) + d))."""
        free = T_r - self.eps * (T_r - S) + self.d
        if free > T_r + self.d:
            return 1.0, self.d, 2
        if free >= self._Tset:
            return 1.0 - self.eps, self.eps * S + self.d, 0
        if self._Tset <= T_r + self.d:
            return 0.0, self._Tset, 1
        return 1.0, self.d, 2

    def hold(self, T_r: float) -> float:
        """Evaporating temperature that puts the outlet (after fans) at the setpoint; at most T_r."""
        return min(T_r - (T_r + self.d - self._Tset) / self.eps, T_r)


class Compressor:
    """Fixed-displacement refrigeration system (with optional LSC) shared by one or more coils."""

    def __init__(self, ref: RefSystem, SST_max: float | None = None, lsc: Subcooler | None = None,
                 name: str = "main"):
        self.ref, self.SST_max, self.lsc, self.name = ref, SST_max, lsc, name
        self._S = _sat_table(ref.refrigerant)[0]
        self._Q = ref.capacity(self._S)
        self._P = lsc.available(ref, self._S) if lsc is not None else np.zeros_like(self._S)
        self.S_lo, self.S_hi = float(self._S[0]), float(self._S[-1])

    def Q_ref(self, S: float) -> float:
        return float(np.interp(S, self._S, self._Q))

    def P_avail(self, S: float) -> float:
        return float(np.interp(S, self._S, self._P))

    def flash_quality(self, S: float, P_lsc: float = 0.0) -> float:
        """Vapor fraction after the expansion valve, with the feed cooled by P_lsc."""
        h_in = self.ref.h_feed(S) - P_lsc / float(self.ref.mass_flow(S))
        return float(self.ref.flash_quality(S, h_in))


def _cell_return(a: float, b: float, units, S, T_guess: float) -> float:
    """Return air of one cell, T_r = a + b * T_mix(T_r), with each unit at suction S[i]. T_mix is
    piecewise linear and rises slower than T_r: Newton on the pieces, bisection as a fallback."""
    C_tot = sum(u.C_air for u in units)

    def mix(T):
        c0 = c1 = 0.0
        for u, s in zip(units, S):
            k, i, _ = u.piece(T, s)
            c1 += u.C_air * k
            c0 += u.C_air * i
        return c0 / C_tot, c1 / C_tot

    T = T_guess
    for _ in range(25):
        c0, c1 = mix(T)
        den = 1.0 - b * c1
        if den <= 1e-12:
            break
        T_new = (a + b * c0) / den
        if abs(T_new - T) <= 1e-12 * (1.0 + abs(T)):
            return T_new
        T = T_new
    h = lambda T: a + b * (lambda m: m[0] + m[1] * T)(mix(T)) - T
    lo, hi = -150.0, 150.0
    while h(lo) < 0.0:
        lo -= 100.0
    while h(hi) > 0.0:
        hi += 100.0
    return brentq(h, lo, hi, xtol=1e-12)


class PlantCell:
    """One cell's air loop in a plant balance: return air T_r = a + b * T_supply, and its coil units,
    each on compressor index group[i]."""

    def __init__(self, a: float, b: float, units: list[CoilUnit], groups: list[int]):
        self.a, self.b, self.units, self.groups = a, b, units, groups


@dataclass(frozen=True)
class PlantBalance:
    cells: tuple             # Balance per cell
    compressors: tuple       # CompressorState per compressor (None if it has no coil running)


def solve_plant(cells: list[PlantCell], compressors: list[Compressor], S_guess=None,
                T_guess=None) -> PlantBalance:
    """Several cells, each with its own air loop and coils, on shared compressors.

    Every coil on a compressor sees the same suction SST. For one compressor (the others held):
      1. free balance: sum of its coils' loads = Q_ref(SST), solved for SST (coils that would push their
         outlet below their setpoint are throttled, their evaporator held above suction);
      2. capped at SST_max (the plant holds suction; the coils get what they need);
      3. if every one of its coils is then throttled, the compressor unloads: SST rises to the lowest
         evaporating temperature that holds a setpoint (that coil sits exactly at its setpoint);
      4. LSC (if any) runs only after a free, flow-limited step 1: full LSC from a second free balance,
         or trimmed so the most demanding coil sits at its setpoint at full compressor flow.
    Compressors couple through the cells' return air; they are solved in turn until the SSTs settle.
    With one cell and one coil per compressor this is the single-unit balance used before.
    """
    nG = len(compressors)
    members = [[(c, i) for c, cell in enumerate(cells) for i, g in enumerate(cell.groups) if g == gi]
               for gi in range(nG)]
    S = [float(compressors[g].ref.SST_design) if S_guess is None or S_guess[g] is None
         or not math.isfinite(S_guess[g]) else float(S_guess[g]) for g in range(nG)]
    T_r = [cell.a + cell.b * cell.a if T_guess is None else T_guess[c] for c, cell in enumerate(cells)]
    for c, cell in enumerate(cells):
        if not math.isfinite(T_r[c]):
            T_r[c] = 0.0

    def solve_cells(which):
        for c in which:
            cell = cells[c]
            T_r[c] = _cell_return(cell.a, cell.b, cell.units, [S[g] for g in cell.groups], T_r[c])

    cells_of = [sorted({c for c, _ in members[g]}) for g in range(nG)]

    def group_state(g):
        """(total load, all coils throttled, lowest hold) of compressor g at the current S."""
        L, all_thr, h_min = 0.0, True, math.inf
        for c, i in members[g]:
            u, Tr = cells[c].units[i], T_r[c]
            k, icpt, reg = u.piece(Tr, S[g])
            T_o = k * Tr + icpt
            L += u.C_air * (Tr + u.d - T_o)
            if reg == 0:
                all_thr = False
            h_min = min(h_min, u.hold(Tr))
        return L, all_thr, h_min

    def at(g, x):
        S[g] = x
        solve_cells(cells_of[g])
        return group_state(g)

    def root(g, lsc):
        comp = compressors[g]
        F = lambda x: (lambda st: st[0] - comp.Q_ref(x) - (comp.P_avail(x) if lsc else 0.0))(at(g, x))
        x0 = min(max(S[g], comp.S_lo), comp.S_hi)
        w = 0.25
        lo, hi = max(x0 - w, comp.S_lo), min(x0 + w, comp.S_hi)
        F_lo, F_hi = F(lo), F(hi)
        while F_lo < 0.0 and lo > comp.S_lo:
            w *= 4.0
            hi, F_hi = lo, F_lo
            lo = max(x0 - w, comp.S_lo)
            F_lo = F(lo)
        while F_hi > 0.0 and hi < comp.S_hi:
            w *= 4.0
            lo, F_lo = hi, F_hi
            hi = min(x0 + w, comp.S_hi)
            F_hi = F(hi)
        if F_lo <= 0.0:
            return lo, "SST floor"
        if F_hi >= 0.0:
            return hi, "SST ceiling"
        return brentq(F, lo, hi, xtol=1e-11), ""

    result = [None] * nG

    def solve_group(g):
        comp = compressors[g]
        S0, lim = root(g, False)
        if comp.SST_max is not None and S0 > comp.SST_max:
            S0, lim = comp.SST_max, "SST max"
        L, all_thr, h_min = at(g, S0)
        if all_thr:
            at(g, h_min)
            return h_min, "supply setpoint", 0.0
        if comp.lsc is None or lim == "SST max":
            return S0, lim, 0.0
        S1, lim1 = root(g, True)
        L, all_thr, h_min = at(g, S1)
        if not all_thr:
            return S1, lim1, comp.P_avail(S1)
        L, _, _ = at(g, h_min)
        return h_min, "supply setpoint", float(np.clip(L - comp.Q_ref(h_min), 0.0, comp.P_avail(h_min)))

    active = [g for g in range(nG) if members[g]]
    for _ in range(200):
        S_old = list(S)
        for g in active:
            result[g] = solve_group(g)
            S[g] = result[g][0]
        solve_cells(range(len(cells)))
        if len(active) <= 1 or max(abs(S[g] - S_old[g]) for g in active) < 1e-10:
            break

    comp_states = []
    for g in range(nG):
        if result[g] is None:
            comp_states.append(None)
            continue
        Sg, lim, P = result[g]
        L, _, _ = group_state(g)
        comp_states.append(CompressorState(compressors[g].name, float(Sg), float(L), float(P),
                                           compressors[g].flash_quality(Sg, P), lim))
    out = []
    for c, cell in enumerate(cells):
        Tr, coils = T_r[c], []
        T_mix = 0.0
        for u, g in zip(cell.units, cell.groups):
            k, icpt, reg = u.piece(Tr, S[g])
            T_o = k * Tr + icpt
            Tc = T_o - u.d
            cs = comp_states[g]
            lim = "supply setpoint" if reg != 0 else cs.limited
            T_ev = S[g] if reg == 0 else (u.hold(Tr) if reg == 1 else Tr)
            coils.append(CoilState(u.name, float(S[g]), float(u.C_air * (Tr - Tc)), float(Tc), float(u.fan_W),
                                   float(u.C_air), lim, cs.Q_lsc, cs.x_flash, float(T_ev)))
            T_mix += u.C_air * T_o
        T_s = T_mix / sum(u.C_air for u in cell.units)
        m = coils[0]
        out.append(Balance(m.SST, float(T_s), float(Tr), float(sum(x.Q for x in coils)), m.limited, m.T_out,
                           float(sum(x.Q_fan for x in coils)), tuple(coils)))
    return PlantBalance(tuple(out), tuple(comp_states))


def solve_parallel(a: float, b: float, units: list[CoilUnit]) -> Balance:
    """One cell whose coil units each have their own refrigeration system (unit.ref, SST_max, lsc)."""
    comps = [Compressor(u.ref, u.SST_max, u.lsc, u.name) for u in units]
    return solve_plant([PlantCell(a, b, units, list(range(len(units))))], comps).cells[0]


def solve_balance(a: float, b: float, C_air: float, coil: Coil, ref: RefSystem, *,
                  fan_W: float = 0.0, SST_max: float | None = None,
                  T_supply_min: float | None = None) -> Balance:
    """Single coil unit: see solve_parallel. Fan heat is added to the air leaving the coil."""
    return solve_parallel(a, b, [CoilUnit(coil, ref, C_air, fan_W, SST_max, T_set=T_supply_min)])


def design_return_balance(coil: Coil, ref: RefSystem, C_air: float) -> Balance:
    """Coil vs refrigeration only: return air held at the coil's design return, no fans or controls."""
    return solve_balance(coil.T_return_design, 0.0, C_air, coil, ref)
