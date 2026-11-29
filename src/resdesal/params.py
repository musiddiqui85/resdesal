"""GCRP-600 reference plant values used by the screening code.

Each value carries its ID in the data sheet of the reference plant (Supplementary
Material S2 of the paper) and its status there: S sourced, D derived, A assumption.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferencePlant:
    capacity: float = 600_000.0  # P2, S. Net product, m³/d
    storage: float = 600_000.0  # P11, S. On-site product storage, m³ (24 h)
    critical_demand: float = 240_000.0  # P12, A. 40% of P2, swept 20-60%
    normal_demand: float = 540_000.0  # P14, A. 90% of P2, swept 85-95%
    train_capacity: float = 37_500.0  # P5, A. First-pass train, m³/d
    med_unit_capacity: float = 29_630.0  # M1, S. MED-TVC unit, m³/d
    msf_unit_capacity: float = 92_600.0  # F1, S. MSF unit, m³/d (Ras Al Khair: 92,582 at design rating)


# Price basis: all capital costs are in 2023 US$. A cost quoted for
# another year is escalated with the annual Chemical Engineering Plant Cost Index (CEPCI) and rounded to a
# whole dollar. The 2013 value agrees with the magazine's report that 2013 was 3.0% below 2012 (584.6). It is used
# for the boiler only.
PRICE_YEAR = 2023
CEPCI = {2013: 567.3, 2016: 541.7, 2020: 596.2, 2023: 797.9}


def to_price_year(value: float, year: int) -> float:
    """``value`` in US$ of ``year``, escalated to US$ of PRICE_YEAR with CEPCI and rounded to a whole dollar."""
    return float(round(value * CEPCI[PRICE_YEAR] / CEPCI[year]))


@dataclass(frozen=True)
class Costs:
    # E1, S. USD per m³/d. Jubail 3A at financial close: USD 650 million for 600,000 m³/d = 1,083 in 2020 US$
    # (ACWA Power, 7 Sep 2020). 1,100 (1,472) until 28 Nov 2026. Range: eight Gulf water-only plants, 1,124-1,751
    swro_capex: float = to_price_year(1_083.0, 2020)  # 1,449
    # E4, S/D. World Bank MED-TVC average of 1,400 in 2016 US$, Gulf contracts 900-1,820
    med_capex: float = to_price_year(1_400.0, 2016)  # 2,062
    med_capex_range: tuple[float, float] = (to_price_year(900.0, 2016), to_price_year(2_300.0, 2016))  # E4: 1,326-3,388
    # F7, S. World Bank 2019 average of 2.1 M USD per MLD (1.7-3.1) in 2016 US$
    msf_capex: float = to_price_year(2_100.0, 2016)  # 3,093
    msf_capex_range: tuple[float, float] = (to_price_year(1_700.0, 2016), to_price_year(2_800.0, 2016))  # F7: 2,504-4,124
    storage_capex: float = 180.0  # E15, D. USD per m³ stored, 2024 contract, taken as 2023 US$ (index about level)
    storage_capex_range: tuple[float, float] = (160.0, 200.0)  # E15, D


GCRP600 = ReferencePlant()
COSTS = Costs()

# Outage durations of the affected production, days.
EVENT_BANDS = {
    "short": 12.0,  # H6, S. Israel 2026, 9-14 d to partial restart
    "long": 55.0,  # H4, S. Barka 2008
    "extreme": 120.0,  # H4 upper bound, unverified. Sensitivity only
}
