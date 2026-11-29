"""Cost per unit of surviving capacity and a lifecycle check on T* (Section 2.5 of the paper).

The capital-only break-even T* = c_b / c_s holds for any measure once c_b is
expressed per m³/d of output that survives the event: a premium paid on K
m³/d that delivers a × f × K during the event costs premium / (a f) per
surviving m³/d. The lifecycle version adds O&M and energy as present values
over the economic life (E17, E18).
"""

from __future__ import annotations

from dataclasses import dataclass

from .params import COSTS, Costs, to_price_year

DISCOUNT_RATE = 0.07  # E17, A
LIFE_YEARS = 25  # E18, S

GAS_PRICE = 2.15  # E9, S. USD/MMBtu
ELECTRICITY_PRICE = 0.061  # E10, S. USD/kWh: Saudi industrial tariff of 23 halalas from 1 Jan 2027 (20 before)
RO_ENERGY = 3.5  # P9, S/A. kWh/m³
MED_ELECTRICITY = 1.8  # M4, S. kWh/m³ (World Bank 2019 1.2-2.5; Arunachalam et al. 2026 1.4-1.8)
MED_STEAM = 137.0 * 24.0 / 29_630.0  # M6 / M1, D. t steam per m³ = 0.111
STEAM_HEAT = 2.36  # A. GJ/t, 10 bar saturated steam from ~100 °C condensate
MSF_ELECTRICITY = 4.0  # F4, S. kWh/m³, range 3.0-5.0 (World Bank 2019: 3.4-4.5)
MSF_STEAM = 1.0 / 9.0  # F2/F8, D. t of brine-heater steam per m³ at GOR 9 = 0.111
MSF_STEAM_HEAT = 2.30  # F8, A. GJ/t, about 2.5 bar saturated steam from ~100 °C condensate
BOILER_EFFICIENCY = 0.85  # S. HHV basis, as the gas price (US EPA 2013 80% HHV; DEA 94% LHV, about 85% HHV)
GJ_PER_MMBTU = 1.055
CCGT_STEAM_PENALTY = 12.0  # X3, S. kWh_e lost per m³ of MED-TVC product, steam only (Arunachalam et al. 2026: 8.4-12.2;
#                            Zeitoun et al. 2023 about 15.5). MED pumps are counted in MED_ELECTRICITY
CCGT_STEAM_PENALTY_MSF = 14.0  # F9, S. kWh_e lost per m³ of MSF product, steam only (Arunachalam et al. 2026: 8.9-13.9)
STORAGE_OM = 0.02  # S. Fraction of storage capex per year (Caldera et al. 2018, Water 10:3, Table A2)
THERMAL_AVAILABILITY = 0.90  # P13, S. MED and MSF units: SWCC Al-Jubail MSF II, 1983-2012 average
LAYUP = 0.003  # E7, D. Fraction of capex per year for a laid-up unit (range 0.001-0.01)
# E4a, S. Gas boiler capex per kW of fuel input (HHV), 2023 US$: Danish Energy Agency datasheets about 86-118, US EPA
# 2013 (WorleyParsons, 120 in 2013 US$) 168. 169 until 28 Nov 2026
BOILER_USD_PER_KW = 120.0
FIXED_OM = 0.02  # E8, S. Fraction of capex per year
DAF_UF_OPEX = 0.02  # A. USD/m³ extra chemicals and energy

# Further cost cases. Not in the base unless stated.
# E22, S. Running costs other than energy, USD per m³ of product, World Bank (2019). Fig. 5.5c (2016 US$, one source for
# all three): RO chemicals 0.07 + membranes 0.03, MED chemicals 0.08, MSF chemicals 0.05. Table 5.3 gives RO chemicals
# 0.02 + membranes and cartridge filters 0.04 instead.
RO_CONSUMABLES_FIG55 = 0.10
RO_CONSUMABLES_T53 = 0.06
MED_CHEMICALS = 0.08
MSF_CHEMICALS = 0.05
UF_MEMBRANES = 0.01  # E24, A. UF membrane replacement, USD/m³ of product, tested 0.005-0.02. No itemised source
# E27, S. Intake plus concentrate and cooling-water disposal as a share of the capital of a thermal plant,
# World Bank (2019) Table A.1: 6.5-8.0% + 3.0-4.0%. The MED capital (E4) is a whole-plant cost that includes them.
THERMAL_INTAKE_SHARE = (0.095, 0.12)
# E9b. Economic gas price, USD/MMBtu. KAPSARC model results: equilibrium price of Saudi gas in 2040 of 3-4 with
# renewable electricity and above 7 without (Matar 2025, KS--2025-DP20), shadow price of imported LNG 7.3-9.5 in
# 2023-2035, real 2016 USD (Shabaneh and Schenckery 2019, KS--2019-DP68). The cases 5 and 9 bracket them.
ECONOMIC_GAS = (5.0, 9.0)
CCGT_HEAT_RATE = 6.8  # E10b, A. MMBtu per MWh, about 50% efficiency
# E10b, D. USD/kWh of capital and O&M of a combined cycle: the 2024 SPPC tariff (0.046, below) less the gas at the
# regulated price (6.8 x 2.15 / 1000 = 0.015), so that economic_power_price(2.15) is that tariff.
NONFUEL_POWER_COST = 0.031
# E10c, S. USD/kWh: value of the CCGT output that steam extraction removes. Saudi CCGT IPPs contracted in 2024
# (Rumah 1/2, Nairiyah 1/2, SPPC) have levelized tariffs of 0.0450-0.0461 USD/kWh, all-in tariffs that cover the gas
# the offtaker supplies (MEED, 19 Nov 2024). Tested down to the fuel cost alone (marginal_ccgt_fuel_cost, 0.015) and
# up to the industrial tariff (0.061), the price at which the grid sells the same power.
STEAM_POWER_PRICE = 0.046
GAS_CO2 = 0.0531  # E28, S. t CO2 per MMBtu of natural gas (US EPA emission factors)


def economic_power_price(gas_price: float) -> float:
    """Electricity at economic cost, USD/kWh, from a gas-fired combined cycle at ``gas_price`` USD/MMBtu."""
    return NONFUEL_POWER_COST + CCGT_HEAT_RATE * gas_price / 1000.0


def extra_co2(source: str, tech: str = "med", penalty: float | None = None) -> float:
    """Extra CO2 of a thermal unit over SWRO, t per m³ of product: the electricity difference and the steam (boiler
    gas, or power lost at the combined cycle, ``penalty`` kWh per m³), with electricity from gas at CCGT_HEAT_RATE."""
    electricity, _, _, base_penalty = THERMAL[tech]
    penalty = base_penalty if penalty is None else penalty
    per_kwh = CCGT_HEAT_RATE * GAS_CO2 / 1000.0
    electric = (electricity - RO_ENERGY) * per_kwh
    if source == "boiler":
        return electric + steam_heat(tech) / BOILER_EFFICIENCY / GJ_PER_MMBTU * GAS_CO2
    if source == "ccgt":
        return electric + penalty * per_kwh
    raise ValueError(source)


def annuity_factor(rate: float = DISCOUNT_RATE, years: int = LIFE_YEARS) -> float:
    """Present value of 1 per year."""
    return (1.0 - (1.0 + rate) ** -years) / rate


# Per thermal technology: electricity (kWh/m³), steam (t/m³), steam heat (GJ/t), CCGT penalty (kWh_e/m³).
THERMAL = {
    "med": (MED_ELECTRICITY, MED_STEAM, STEAM_HEAT, CCGT_STEAM_PENALTY),
    "msf": (MSF_ELECTRICITY, MSF_STEAM, MSF_STEAM_HEAT, CCGT_STEAM_PENALTY_MSF),
}


def steam_heat(tech: str = "med") -> float:
    """Steam heat per m³ of product, GJ."""
    _, steam, heat, _ = THERMAL[tech]
    return steam * heat


def boiler_capex(tech: str = "med", efficiency: float | None = None, usd_per_kw: float | None = None) -> float:
    """Auxiliary boiler capex, USD per m³/d of thermal capacity (E4a, D)."""
    fuel_kw = steam_heat(tech) / (efficiency or BOILER_EFFICIENCY) * 1e6 / 86_400.0
    return (usd_per_kw or BOILER_USD_PER_KW) * fuel_kw


def boiler_fuel_cost(gas_price: float = GAS_PRICE, tech: str = "med", efficiency: float | None = None) -> float:
    """Gas cost of thermal steam from an auxiliary boiler, USD per m³ of product."""
    mmbtu = steam_heat(tech) / (efficiency or BOILER_EFFICIENCY) / GJ_PER_MMBTU
    return mmbtu * gas_price


def marginal_ccgt_fuel_cost(gas_price: float = GAS_PRICE) -> float:
    """Fuel cost of one kWh from the combined cycle, USD/kWh: the value of lost output if no capacity is lost."""
    return CCGT_HEAT_RATE * gas_price / 1000.0


def med_energy_premium(source: str, gas_price: float = GAS_PRICE, power_price: float = ELECTRICITY_PRICE,
                       tech: str = "med", steam_power_price: float = None) -> float:
    """Extra energy cost of MED (or MSF, ``tech="msf"``) over SWRO, USD per m³ of product, at base load.

    Electricity the plant buys or saves is priced at ``power_price``. Steam from the combined cycle is priced at
    ``steam_power_price``, the value of the turbine output it removes (STEAM_POWER_PRICE by default).
    """
    electricity, _, _, penalty = THERMAL[tech]
    electric = (electricity - RO_ENERGY) * power_price
    if source == "boiler":
        return electric + boiler_fuel_cost(gas_price, tech)
    if source == "ccgt":
        return electric + penalty * (STEAM_POWER_PRICE if steam_power_price is None else steam_power_price)
    raise ValueError(source)


@dataclass(frozen=True)
class Measure:
    """A way of buying surviving capacity, per m³/d of the capacity installed."""

    label: str
    capex: float  # USD per m³/d installed (premium over SWRO if it replaces SWRO)
    survival: float  # a × f: surviving output per m³/d installed
    om_fraction: float = 0.0  # fraction of capex per year
    energy: float = 0.0  # USD per m³ of product, extra over SWRO
    utilisation: float = 0.0  # fraction of the year the extra energy is paid
    basis: str = "firm"  # "expected" when survival is a probability-weighted output (second site)

    def capex_per_surviving(self) -> float:
        return self.capex / self.survival

    def lifecycle_per_surviving(self, rate: float = DISCOUNT_RATE, years: int = LIFE_YEARS) -> float:
        af = annuity_factor(rate, years)
        annual = self.om_fraction * self.capex + self.energy * 365.0 * self.utilisation
        return (self.capex + annual * af) / self.survival


def storage_lifecycle(costs: Costs = COSTS, rate: float = DISCOUNT_RATE, years: int = LIFE_YEARS) -> float:
    """Lifecycle cost of storage, USD per m³."""
    return costs.storage_capex * (1.0 + STORAGE_OM * annuity_factor(rate, years))


def measures(costs: Costs = COSTS, bloom_survival: dict[str, float] | None = None) -> list[Measure]:
    """Surviving-capacity measures for GCRP-600 under a severe bloom (base values)."""
    f = {"daf_uf": 0.8, "site_b": 0.3, "med_process": 1.0, "msf_process": 1.0, "subsurface": 1.0,
         **(bloom_survival or {})}
    c_ro, c_med, c_msf = costs.swro_capex, costs.med_capex, costs.msf_capex
    boiler, boiler_msf = boiler_capex(), boiler_capex("msf")
    return [
        Measure("A1 DAF+UF retrofit", 0.08 * c_ro, 0.95 * f["daf_uf"], FIXED_OM, DAF_UF_OPEX, 0.95),
        Measure("A2 Subsurface intake", 0.13 * c_ro, 0.95 * f["subsurface"], FIXED_OM),
        # Site B is unaffected with probability 0.3: 0.285 is expected output, not firm capacity.
        Measure("A3 Second RO site", 0.15 * c_ro, 0.95 * f["site_b"], FIXED_OM, basis="expected"),
        Measure("A4 Hybrid MED, CCGT steam", c_med - c_ro, THERMAL_AVAILABILITY * f["med_process"], FIXED_OM,
                med_energy_premium("ccgt"), THERMAL_AVAILABILITY),
        Measure("A5 Hybrid MED, own boiler", c_med - c_ro + boiler, THERMAL_AVAILABILITY * f["med_process"], FIXED_OM,
                med_energy_premium("boiler"), THERMAL_AVAILABILITY),
        # A5 at half load in normal times is not listed: the plant would then deliver less than normal demand.
        Measure("Standby MED + boiler (added)", c_med + boiler, THERMAL_AVAILABILITY * f["med_process"], LAYUP),
        Measure("A6 Hybrid MSF, CCGT steam", c_msf - c_ro, THERMAL_AVAILABILITY * f["msf_process"], FIXED_OM,
                med_energy_premium("ccgt", tech="msf"), THERMAL_AVAILABILITY),
        Measure("A7 Hybrid MSF, own boiler", c_msf - c_ro + boiler_msf, THERMAL_AVAILABILITY * f["msf_process"], FIXED_OM,
                med_energy_premium("boiler", tech="msf"), THERMAL_AVAILABILITY),
    ]
