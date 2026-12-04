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
Fixed compressor displacement (volumetric flow at suction), sized at the
design point:  V_dot = Q_d / (rho_g(SST_d) * (h_g(SST_d) - h_feed)).
At any SST:    m_dot = V_dot * rho_g(SST),  Q_ref = m_dot * (h_g(SST) - h_feed).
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
Within a time step the pallet states are frozen, so cell return air is linear
in supply air: T_r = a + b * T_s (see Lane.linear_return). One or more coil
units (coil + its own fans + its own refrigeration system) run in parallel:
each takes return air, and their outlets mix into the supply air.

For one unit at a fixed airflow, the free balance Q_coil = Q_ref fixes SST as a
function of return air alone:  C eps (T_r - SST) = Q_ref(SST), i.e.
T_r = SST + Q_ref(SST) / (C eps), which is tabulated once per unit and inverted
by interpolation (exact for the tabulated Q_ref). Each unit's outlet is then
T_c = T_r - eps (T_r - SST) + fan heat; the mixed supply is the C-weighted mean,
and T_r = a + b * T_s(T_r) has one root (the right side rises slower than T_r),
found with brentq.

Controls: a unit whose free SST is above its SST_max is held at SST_max and the
coil gets what it needs. Each unit has its own supply-air setpoint (air leaving
that unit, after its fans): if its free outlet would be colder, its SST is raised
(down to zero load) to hold the outlet at the setpoint. So the boost can deliver
-50 while the main coil holds -30; the supply air entering the pallets is their
C-weighted mix. Each unit's outlet stays continuous and rises no faster than
return air, so the single brentq root above covers the controlled case too. As
the pallets cool, return air keeps falling while SST rises.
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
    T_feed: float | None = None   # degC, liquid entering the expansion valve; None = saturated at SST (no flash)

    def __post_init__(self):
        if self.refrigerant not in REFRIGERANTS:
            raise ValueError(f"Unknown refrigerant {self.refrigerant}")
        T = _sat_table(self.refrigerant)[0]
        if not (T[0] <= self.SST_design <= T[-1]):
            raise ValueError(f"Design SST outside {self.refrigerant} range "
                             f"({T[0]:.1f} to {T[-1]:.1f} C).")
        if self.Q_design <= 0:
            raise ValueError("Refrigeration design power must be positive.")
        if self.T_feed is not None:
            liquid_enthalpy(self.refrigerant, self.T_feed)          # range check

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
        """Suction volumetric flow, m^3/s."""
        return self.Q_design / float(self.volumetric_capacity(self.SST_design))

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
    SST: float
    Q: float                 # W, coil load
    T_out: float             # air leaving the coil, before fan heat
    Q_fan: float             # W
    C_air: float             # W/K
    limited: str = ""
    Q_lsc: float = 0.0       # W, liquid subcooling (part of Q)
    x_flash: float = float("nan")   # vapor fraction after the expansion valve

    @property
    def T_supply(self) -> float:
        """Air leaving this unit, after its fan heat."""
        return self.T_out + self.Q_fan / self.C_air


@dataclass(frozen=True)
class Balance:
    SST: float               # first (main) unit
    T_supply: float          # mixed air entering the pallets (coil outlets + fan heat)
    T_return: float          # air leaving the pallets = entering every coil
    Q: float                 # W, total coil load (= pallet load + fan heat)
    limited: str = ""        # first unit: "" | "SST max" | "supply setpoint" | "SST floor" | "SST ceiling"
    T_coil_out: float = float("nan")   # first unit, before fan heat
    Q_fan: float = 0.0       # W, all units
    coils: tuple = ()        # CoilState per unit


class CoilUnit:
    """A coil with its own fans and refrigeration system, at a fixed airflow."""

    def __init__(self, coil: Coil, ref: RefSystem, C_air: float, fan_W: float = 0.0,
                 SST_max: float | None = None, name: str = "main", T_set: float | None = None,
                 lsc: Subcooler | None = None):
        """T_set: lowest allowed air temperature leaving this unit (after its fans); None = no limit.
        lsc: liquid subcooler on this unit's refrigeration system (None = no LSC)."""
        self.name, self.C_air, self.fan_W, self.SST_max, self.T_set = name, C_air, fan_W, SST_max, T_set
        self.ref, self.lsc = ref, lsc
        self.eps = coil.effectiveness(C_air)
        self.d = fan_W / C_air
        S = _sat_table(ref.refrigerant)[0]
        self._S = S
        self._Q = ref.capacity(S)
        self._Tr = S + self._Q / (self.eps * C_air)        # return air at which free SST = S
        if lsc is not None:
            self._P = lsc.available(ref, S)
            self._Tr_lsc = S + (self._Q + self._P) / (self.eps * C_air)

    def free_SST(self, T_r: float, lsc: bool = False) -> tuple[float, str]:
        Tr = self._Tr_lsc if lsc else self._Tr
        if T_r <= Tr[0]:
            S, lim = float(self._S[0]), "SST floor"
        elif T_r >= Tr[-1]:
            S, lim = float(self._S[-1]), "SST ceiling"
        else:
            S, lim = float(np.interp(T_r, Tr, self._S)), ""
        if self.SST_max is not None and S > self.SST_max:
            S, lim = self.SST_max, "SST max"
        return S, lim

    def T_coil(self, T_r: float, SST: float) -> float:
        """Air leaving the coil, before fan heat."""
        return T_r - self.eps * (T_r - SST)

    def _S_hold(self, T_r: float) -> float:
        """SST that puts this unit's outlet (after fan heat) exactly at its setpoint."""
        return T_r - (T_r + self.d - self.T_set) / self.eps

    def _too_cold(self, T_r: float, S: float) -> bool:
        return self.T_set is not None and self.T_coil(T_r, S) + self.d < self.T_set

    def operate(self, T_r: float) -> tuple[float, str, float]:
        """(SST, limit, LSC power W) with controls: free balance, then held at the supply setpoint if the
        outlet would be colder. Throttling stops at zero load (SST = return air): the coil never heats the air.

        LSC only runs while the compressor is flow-limited (free balance below SST_max and the outlet
        not below its setpoint without LSC). Full LSC if the outlet stays at or above the setpoint;
        otherwise LSC is trimmed so the outlet sits at the setpoint at full compressor flow.
        """
        S, lim = self.free_SST(T_r)
        if self._too_cold(T_r, S):
            return min(self._S_hold(T_r), T_r), "supply setpoint", 0.0
        if self.lsc is None or lim == "SST max":
            return S, lim, 0.0
        S1, lim1 = self.free_SST(T_r, lsc=True)
        if not self._too_cold(T_r, S1):
            return S1, lim1, float(np.interp(S1, self._S, self._P))
        S_h = self._S_hold(T_r)                                   # between S1 and S
        P = self.C_air * self.eps * (T_r - S_h) - float(np.interp(S_h, self._S, self._Q))
        return S_h, "supply setpoint", float(np.clip(P, 0.0, np.interp(S_h, self._S, self._P)))

    def flash_quality(self, SST: float, P_lsc: float = 0.0) -> float:
        """Vapor fraction after the expansion valve, with the feed cooled by P_lsc."""
        h_in = self.ref.h_feed(SST) - P_lsc / float(self.ref.mass_flow(SST))
        return float(self.ref.flash_quality(SST, h_in))


def solve_parallel(a: float, b: float, units: list[CoilUnit]) -> Balance:
    """Close coils + refrigeration + load with cell return air T_r = a + b * T_supply.

    Each unit runs at its own controls (CoilUnit.operate); the supply air is their C-weighted mix.
    """
    C_tot = sum(u.C_air for u in units)

    def states(T_r):
        return [u.operate(T_r) for u in units]

    def T_mix(T_r, SSTs):
        return sum(u.C_air * (u.T_coil(T_r, S) + u.d) for u, S in zip(units, SSTs)) / C_tot

    def h(T_r):
        return a + b * T_mix(T_r, [st[0] for st in states(T_r)]) - T_r

    lo, hi = -150.0, 150.0
    while h(lo) < 0.0:
        lo -= 100.0
    while h(hi) > 0.0:
        hi += 100.0
    T_r = brentq(h, lo, hi, xtol=1e-10)
    st = states(T_r)
    SSTs = [S for S, _, _ in st]

    coils = []
    for u, (S, lim, P) in zip(units, st):
        Tc = u.T_coil(T_r, S)
        coils.append(CoilState(u.name, float(S), float(u.C_air * (T_r - Tc)), float(Tc), float(u.fan_W),
                               float(u.C_air), lim, float(P), u.flash_quality(S, P)))
    T_s = T_mix(T_r, SSTs)
    m = coils[0]
    return Balance(m.SST, float(T_s), float(T_r), float(sum(c.Q for c in coils)), m.limited, m.T_out,
                   float(sum(c.Q_fan for c in coils)), tuple(coils))


def solve_balance(a: float, b: float, C_air: float, coil: Coil, ref: RefSystem, *,
                  fan_W: float = 0.0, SST_max: float | None = None,
                  T_supply_min: float | None = None) -> Balance:
    """Single coil unit: see solve_parallel. Fan heat is added to the air leaving the coil."""
    return solve_parallel(a, b, [CoilUnit(coil, ref, C_air, fan_W, SST_max, T_set=T_supply_min)])


def design_return_balance(coil: Coil, ref: RefSystem, C_air: float) -> Balance:
    """Coil vs refrigeration only: return air held at the coil's design return, no fans or controls."""
    return solve_balance(coil.T_return_design, 0.0, C_air, coil, ref)
