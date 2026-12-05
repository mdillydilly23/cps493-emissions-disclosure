"""Construct the company-day teaching dataset.

Companies are fictional. Sector levels follow published orders of magnitude:
process industries and power generation are far more carbon-intensive per
dollar of revenue than retail or software, and regional grid factors span
roughly 0.25 to 0.70 tCO2e per MWh. The file is not a copy of any filing.

Each company keeps one sector and one industry. Every calendar day from the
first reporting year through the last is its own row. Energy and activity
quantities are that day's amount; revenue, workforce, and management stay
annual. Activity that is not part of the business is stored as 0. Emissions
are then a noisy function of the drivers that belong to the sector, so a mill
and a retailer are not on the same scale and are not driven by the same columns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    AGRICULTURE_SECTOR,
    COMPANY_COL,
    COMPANY_NAME_COL,
    COMPANIES_PER_INDUSTRY,
    DATASET_SEED,
    DATASET_YEARS,
    DATE_COL,
    ENERGY_SECTOR,
    FEATURE_DICTIONARY,
    FEATURE_GROUPS,
    FULL_DATA,
    HIGH_EMITTER_TRAIN_QUANTILE,
    ID_COLS,
    INDUSTRY_COL,
    CLASSIFICATION_TARGET,
    INTENSITY_COL,
    IT_SECTOR,
    LEAKAGE_COLS,
    MANUFACTURING_SECTOR,
    MAX_FEATURE_CORRELATION,
    MIN_OPERATIONAL_FEATURES,
    OPERATIONAL_COL,
    REGRESSION_TARGET,
    REVENUE_COL,
    RETAIL_SECTOR,
    SCOPE1_COL,
    SCOPE2_COL,
    SECTOR_COL,
    SECTORS,
    TRANSPORT_SECTOR,
    YEAR_COL,
    operational_feature_names,
)

INDUSTRY_BY_SECTOR: dict[str, tuple[str, ...]] = {
    MANUFACTURING_SECTOR: ("Steel", "Cement", "Chemicals"),
    RETAIL_SECTOR: ("General Merchandise", "Grocery", "Apparel"),
    ENERGY_SECTOR: ("Power Generation", "Oil and Gas", "Fuel Supply"),
    TRANSPORT_SECTOR: ("Trucking", "Shipping", "Aviation"),
    AGRICULTURE_SECTOR: ("Crops", "Livestock", "Mixed Farming"),
    IT_SECTOR: ("Data Centers", "Software", "Electronics"),
}

# Log of tonnes per million USD of revenue, before company-level driver shifts.
_LOG_INTENSITY_BASE = {
    (MANUFACTURING_SECTOR, "Steel"): 7.70,
    (MANUFACTURING_SECTOR, "Cement"): 7.25,
    (MANUFACTURING_SECTOR, "Chemicals"): 6.55,
    (RETAIL_SECTOR, "Grocery"): 3.35,
    (RETAIL_SECTOR, "General Merchandise"): 2.75,
    (RETAIL_SECTOR, "Apparel"): 2.25,
    (ENERGY_SECTOR, "Power Generation"): 6.80,
    (ENERGY_SECTOR, "Oil and Gas"): 6.30,
    (ENERGY_SECTOR, "Fuel Supply"): 5.70,
    (TRANSPORT_SECTOR, "Aviation"): 5.45,
    (TRANSPORT_SECTOR, "Shipping"): 5.00,
    (TRANSPORT_SECTOR, "Trucking"): 4.60,
    (AGRICULTURE_SECTOR, "Livestock"): 5.15,
    (AGRICULTURE_SECTOR, "Crops"): 4.55,
    (AGRICULTURE_SECTOR, "Mixed Farming"): 4.85,
    (IT_SECTOR, "Data Centers"): 4.05,
    (IT_SECTOR, "Electronics"): 3.15,
    (IT_SECTOR, "Software"): 2.45,
}

_REGIONS = ("US West", "EU", "US Midwest", "Asia Coal Grid")
_GRID_T_PER_MWH = {
    "US West": 0.25,
    "EU": 0.28,
    "US Midwest": 0.48,
    "Asia Coal Grid": 0.70,
}
_PRICE_USD_PER_MWH = {
    "US West": 115.0,
    "EU": 135.0,
    "US Midwest": 88.0,
    "Asia Coal Grid": 72.0,
}

# Columns set to 0 outside these sectors. Order follows SECTORS.
ZERO_OUTSIDE: dict[str, frozenset[str]] = {
    "Process_Throughput_Tonnes": frozenset({MANUFACTURING_SECTOR}),
    "Recycled_Input_Share": frozenset({MANUFACTURING_SECTOR}),
    "Material_Input_Tonnes": frozenset({MANUFACTURING_SECTOR, AGRICULTURE_SECTOR}),
    "Steam_Purchased_GJ": frozenset({MANUFACTURING_SECTOR, ENERGY_SECTOR}),
    "Onsite_Generation_MWh": frozenset(
        {MANUFACTURING_SECTOR, ENERGY_SECTOR, TRANSPORT_SECTOR, IT_SECTOR}
    ),
    "Vehicle_Km": frozenset({TRANSPORT_SECTOR}),
    "Average_Load_Factor": frozenset({TRANSPORT_SECTOR}),
    "Generation_MWh": frozenset({ENERGY_SECTOR}),
    "Fossil_Generation_Share": frozenset({ENERGY_SECTOR}),
    "Data_Center_IT_Load_MWh": frozenset({IT_SECTOR}),
    "Power_Usage_Effectiveness": frozenset({IT_SECTOR}),
    "Agricultural_Land_Ha": frozenset({AGRICULTURE_SECTOR}),
    "Fertilizer_kg_per_Ha": frozenset({AGRICULTURE_SECTOR}),
    "Livestock_Animal_Units": frozenset({AGRICULTURE_SECTOR}),
    "Cold_Chain_Share": frozenset({RETAIL_SECTOR, AGRICULTURE_SECTOR, MANUFACTURING_SECTOR}),
}

_SCALED_WITH_ACTIVITY = (
    REVENUE_COL,
    "Employees",
    "Total_Assets_USD_Millions",
    "Floor_Area_m2",
    "Purchased_Electricity_MWh",
    "Fuel_Consumption_GJ",
    "Onsite_Generation_MWh",
    "Steam_Purchased_GJ",
    "Process_Throughput_Tonnes",
    "Material_Input_Tonnes",
    "Freight_Tonne_Km",
    "Vehicle_Km",
    "Generation_MWh",
    "Data_Center_IT_Load_MWh",
    "Agricultural_Land_Ha",
    "Livestock_Animal_Units",
    "Water_Withdrawal_m3",
    "Waste_Generated_Tonnes",
)

_ADJECTIVES = (
    "Northline", "Harbor", "Cedar", "Prairie", "Summit", "Redwood",
    "Lakeshore", "Ironwood", "Bluefield", "Granite", "Willow", "Copperline",
    "Fairway", "Stonebridge", "Maple", "Brighton",
)
_NOUNS = (
    "Works", "Goods", "Holdings", "Partners", "Industries", "Supply",
    "Systems", "Group", "Resources", "Logistics", "Mills", "Farms",
    "Retail", "Energy", "Transit", "Digital",
)

# unit, description. applies_to is derived from ZERO_OUTSIDE when present.
_DETAILS: dict[str, tuple[str, str]] = {
    COMPANY_COL: ("id", "Fictional company identifier. Constant across days."),
    COMPANY_NAME_COL: ("name", "Fictional name. Not a listed company."),
    DATE_COL: ("date", "Calendar date. One row is one company on this day."),
    SECTOR_COL: ("category", "Sector the company operates in. Constant across years."),
    INDUSTRY_COL: ("category", "Industry inside the sector. Constant across years."),
    "Region": ("category", "Headquarters region. Sets the external grid factor."),
    YEAR_COL: ("year", "Reporting year."),
    "Company_Age_Years": ("years", "Years since the company was formed."),
    "Publicly_Listed": ("0/1", "1 if the company has a public listing."),
    REVENUE_COL: ("million USD", "Annual revenue."),
    "Employees": ("people", "Average headcount during the year."),
    "Total_Assets_USD_Millions": ("million USD", "Total assets at year end."),
    "Operating_Sites": ("sites", "Stores, plants, or other operated sites."),
    "Floor_Area_m2": ("m2", "Operated floor area, excluding farmland."),
    "Purchased_Electricity_MWh": ("MWh", "Electricity bought from the grid on this date."),
    "Fuel_Consumption_GJ": ("GJ", "Fuel burned on site or in the company's vehicles on this date."),
    "Renewable_Electricity_Share": ("share", "Share of purchased electricity that is renewable."),
    "Onsite_Generation_MWh": (
        "MWh",
        "Electricity generated on site on this date. 0 where the company does not generate.",
    ),
    "Grid_Emission_Factor_t_per_MWh": (
        "tCO2e/MWh",
        "Regional grid factor for the year. External; not computed from the company.",
    ),
    "Energy_Price_USD_per_MWh": ("USD/MWh", "Average price the company paid for electricity."),
    "Steam_Purchased_GJ": ("GJ", "Steam purchased on this date. 0 for businesses that do not buy steam."),
    "Process_Throughput_Tonnes": (
        "tonnes",
        "Physical output of a process plant on this date. 0 outside heavy manufacturing.",
    ),
    "Thermal_Efficiency_Percent": (
        "percent",
        "Conversion or heating efficiency. Higher means less fuel per unit of useful energy.",
    ),
    "Material_Input_Tonnes": (
        "tonnes",
        "Raw material processed on this date. Used by manufacturing and agriculture.",
    ),
    "Recycled_Input_Share": ("share", "Share of process input that is recycled. 0 outside manufacturing."),
    "Freight_Tonne_Km": ("tonne-km", "Freight moved for the company on this date, all modes."),
    "Road_Freight_Share": ("share", "Share of freight tonne-km moved by road."),
    "Air_Freight_Share": ("share", "Share of freight tonne-km moved by air."),
    "Vehicle_Km": (
        "km",
        "Distance traveled by the company's own vehicles on this date. 0 outside transport.",
    ),
    "Average_Load_Factor": (
        "share",
        "Share of vehicle capacity that is used. 0 outside transport.",
    ),
    "Generation_MWh": (
        "MWh",
        "Electricity generated for sale on this date. 0 outside the energy sector.",
    ),
    "Fossil_Generation_Share": (
        "share",
        "Share of generated electricity from fossil fuel. 0 outside the energy sector.",
    ),
    "Data_Center_IT_Load_MWh": (
        "MWh",
        "Electricity consumed by IT equipment on this date. 0 outside information technology.",
    ),
    "Power_Usage_Effectiveness": (
        "ratio",
        "Data-center overhead (total energy over IT energy). 0 outside information technology.",
    ),
    "Agricultural_Land_Ha": ("hectares", "Farmland operated. 0 outside agriculture."),
    "Fertilizer_kg_per_Ha": ("kg/ha", "Fertilizer applied per hectare. 0 outside agriculture."),
    "Livestock_Animal_Units": (
        "animal units",
        "Livestock intensity. 0 outside agriculture, and 0 for crop specialists.",
    ),
    "Supplier_Count": ("suppliers", "Number of suppliers paid during the year."),
    "Average_Supplier_Distance_Km": ("km", "Average distance to direct suppliers."),
    "Inventory_Turnover": ("turns/year", "Cost of goods sold divided by average inventory."),
    "Cold_Chain_Share": (
        "share",
        "Share of throughput that is refrigerated. 0 for sectors without a cold chain.",
    ),
    "Has_Science_Based_Target": ("0/1", "1 if the company has a science-based reduction target."),
    "Target_Reduction_Percent": (
        "percent",
        "Stated emissions reduction. Companies without a formal target can still state a small ambition.",
    ),
    "Years_to_Target": ("years", "Years until the stated target date."),
    "Assurance_Level": ("category", "Third-party assurance of the emissions disclosure."),
    "Discloses_Scope3": ("0/1", "1 if the company publishes a scope 3 total. The total itself is not a column."),
    "Strategy_Spend_Share_of_Revenue": ("share", "Climate-strategy spending as a share of revenue."),
    "Internal_Carbon_Price_USD": (
        "USD/tCO2e",
        "Price the company uses internally for decisions. Not a tax computed from its emissions.",
    ),
    "Board_Climate_Oversight": ("0/1", "1 if the board has a named climate committee or duty."),
    "Female_Management_Percent": ("percent", "Share of managers who are women."),
    "Recordable_Injury_Rate": ("rate", "Recordable injuries per 200,000 hours."),
    "Training_Hours_per_Employee": ("hours", "Training hours per employee."),
    "Voluntary_Turnover_Percent": ("percent", "Voluntary turnover during the year."),
    "Unionized_Workforce_Share": ("share", "Share of employees covered by a union agreement."),
    "Local_Sourcing_Share": ("share", "Share of procurement spent in the headquarters region."),
    "Operating_Margin": ("share", "Operating income divided by revenue. Can be negative."),
    "Capex_Share_of_Revenue": ("share", "Capital expenditure divided by revenue."),
    "RD_Share_of_Revenue": ("share", "Research and development divided by revenue."),
    "Debt_to_Assets": ("ratio", "Total debt divided by total assets."),
    "Environmental_Capex_Share": ("share", "Capital expenditure tagged as environmental, divided by revenue."),
    "Water_Withdrawal_m3": ("m3", "Water withdrawn on this date. Not a greenhouse-gas total."),
    "Waste_Generated_Tonnes": ("tonnes", "Waste generated on this date. Not a greenhouse-gas total."),
    "Waste_Recycled_Share": ("share", "Share of waste sent to recycling."),
    SCOPE1_COL: ("tCO2e", "Direct emissions on this date. Used only to build the targets."),
    SCOPE2_COL: (
        "tCO2e",
        "Indirect emissions from purchased energy on this date. Used only to build the targets.",
    ),
    OPERATIONAL_COL: ("tCO2e", "Scope 1 plus scope 2 on this date. Used only to build the targets."),
    INTENSITY_COL: (
        "tCO2e per million USD",
        "This date's operational emissions, scaled to a full year, divided by annual revenue. "
        "The targets compare this intensity with sector peers.",
    ),
}


def _by_sector(values: dict[str, float], sector: np.ndarray) -> np.ndarray:
    return np.array([values[name] for name in sector], dtype=float)


def _mask(sector: np.ndarray, allowed: frozenset[str]) -> np.ndarray:
    return np.isin(sector, list(allowed))


def _clip(values: np.ndarray, low: float, high: float | None = None) -> np.ndarray:
    out = np.maximum(values, low)
    if high is not None:
        out = np.minimum(out, high)
    return out


def _sized(
    median_by_sector: dict[str, float],
    elasticity: float,
    noise: float,
    sector: np.ndarray,
    revenue: np.ndarray,
    revenue_median: dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sector median times a damped function of revenue and an independent shock."""
    relative = revenue / _by_sector(revenue_median, sector)
    draw = _by_sector(median_by_sector, sector) * np.exp(
        elasticity * np.log(relative) + rng.normal(0.0, noise, len(sector))
    )
    return draw


def _company_frame(rng: np.random.Generator, n_per_industry: int) -> pd.DataFrame:
    sectors: list[str] = []
    industries: list[str] = []
    for sector, names in INDUSTRY_BY_SECTOR.items():
        for industry in names:
            sectors.extend([sector] * n_per_industry)
            industries.extend([industry] * n_per_industry)
    sector = np.array(sectors)
    industry = np.array(industries)
    n = len(sector)
    is_mfg = sector == MANUFACTURING_SECTOR
    is_retail = sector == RETAIL_SECTOR
    is_energy = sector == ENERGY_SECTOR
    is_transport = sector == TRANSPORT_SECTOR
    is_ag = sector == AGRICULTURE_SECTOR
    is_it = sector == IT_SECTOR

    revenue_median = {
        MANUFACTURING_SECTOR: 900.0,
        RETAIL_SECTOR: 700.0,
        ENERGY_SECTOR: 1600.0,
        TRANSPORT_SECTOR: 650.0,
        AGRICULTURE_SECTOR: 220.0,
        IT_SECTOR: 850.0,
    }
    revenue_sigma = {
        MANUFACTURING_SECTOR: 0.40,
        RETAIL_SECTOR: 1.05,
        ENERGY_SECTOR: 0.50,
        TRANSPORT_SECTOR: 0.48,
        AGRICULTURE_SECTOR: 0.55,
        IT_SECTOR: 0.58,
    }
    revenue = np.exp(
        np.log(_by_sector(revenue_median, sector)) + rng.normal(0.0, _by_sector(revenue_sigma, sector))
    )
    revenue = np.maximum(revenue, 12.0)

    def sized(medians: dict[str, float], elasticity: float, noise: float) -> np.ndarray:
        return _sized(medians, elasticity, noise, sector, revenue, revenue_median, rng)

    employees = sized(
        {
            MANUFACTURING_SECTOR: 2800,
            RETAIL_SECTOR: 9000,
            ENERGY_SECTOR: 2200,
            TRANSPORT_SECTOR: 3500,
            AGRICULTURE_SECTOR: 600,
            IT_SECTOR: 2400,
        },
        0.30,
        0.58,
    )
    assets = sized(
        {
            MANUFACTURING_SECTOR: 1400,
            RETAIL_SECTOR: 900,
            ENERGY_SECTOR: 3200,
            TRANSPORT_SECTOR: 1100,
            AGRICULTURE_SECTOR: 280,
            IT_SECTOR: 1300,
        },
        0.28,
        0.60,
    )
    sites = sized(
        {
            MANUFACTURING_SECTOR: 4,
            RETAIL_SECTOR: 70,
            ENERGY_SECTOR: 8,
            TRANSPORT_SECTOR: 18,
            AGRICULTURE_SECTOR: 3,
            IT_SECTOR: 5,
        },
        0.22,
        0.65,
    )
    floor = sized(
        {
            MANUFACTURING_SECTOR: 70_000,
            RETAIL_SECTOR: 180_000,
            ENERGY_SECTOR: 25_000,
            TRANSPORT_SECTOR: 40_000,
            AGRICULTURE_SECTOR: 6_000,
            IT_SECTOR: 35_000,
        },
        0.28,
        0.62,
    )
    electricity = sized(
        {
            MANUFACTURING_SECTOR: 80_000,
            RETAIL_SECTOR: 55_000,
            ENERGY_SECTOR: 40_000,
            TRANSPORT_SECTOR: 18_000,
            AGRICULTURE_SECTOR: 4_000,
            IT_SECTOR: 90_000,
        },
        0.32,
        0.55,
    )
    fuel = sized(
        {
            MANUFACTURING_SECTOR: 4_000_000,
            RETAIL_SECTOR: 80_000,
            ENERGY_SECTOR: 1_200_000,
            TRANSPORT_SECTOR: 2_500_000,
            AGRICULTURE_SECTOR: 180_000,
            IT_SECTOR: 25_000,
        },
        0.30,
        0.58,
    )
    throughput = sized(
        {name: 1_500_000 if name == MANUFACTURING_SECTOR else 1.0 for name in SECTORS},
        0.40,
        0.48,
    )
    throughput_mult = {"Steel": 1.5, "Cement": 2.4, "Chemicals": 0.65}
    for name, mult in throughput_mult.items():
        throughput[industry == name] *= mult
    throughput = np.where(is_mfg, throughput, 0.0)

    material = np.zeros(n)
    material[is_mfg] = throughput[is_mfg] * np.exp(rng.normal(0.4, 0.62, int(is_mfg.sum())))
    material[is_ag] = sized(
        {name: 40_000 if name == AGRICULTURE_SECTOR else 1.0 for name in SECTORS},
        0.25,
        0.55,
    )[is_ag]

    recycled = np.where(is_mfg, rng.uniform(0.02, 0.72, n), 0.0)
    efficiency = _clip(rng.normal(62.0, 15.0, n) + np.where(is_mfg, 2.0, 0.0), 28.0, 92.0)

    freight = sized(
        {
            MANUFACTURING_SECTOR: 8e7,
            RETAIL_SECTOR: 5e7,
            ENERGY_SECTOR: 2e7,
            TRANSPORT_SECTOR: 2e8,
            AGRICULTURE_SECTOR: 8e6,
            IT_SECTOR: 4e6,
        },
        0.25,
        0.62,
    )
    road = rng.uniform(0.25, 0.80, n)
    air = rng.uniform(0.0, 0.18, n)
    road = np.where(industry == "Aviation", rng.uniform(0.05, 0.30, n), road)
    air = np.where(industry == "Aviation", rng.uniform(0.28, 0.62, n), air)
    air = np.where(industry == "Shipping", rng.uniform(0.0, 0.05, n), air)
    too_much = road + air > 0.97
    scale = np.where(too_much, 0.97 / (road + air), 1.0)
    road *= scale
    air *= scale

    vehicle = np.where(
        is_transport,
        sized(
            {name: 4e7 if name == TRANSPORT_SECTOR else 1.0 for name in SECTORS},
            0.35,
            0.50,
        ),
        0.0,
    )
    load = np.where(is_transport, rng.uniform(0.32, 0.92, n), 0.0)

    generation = np.where(
        is_energy,
        sized(
            {name: 8e6 if name == ENERGY_SECTOR else 1.0 for name in SECTORS},
            0.40,
            0.55,
        ),
        0.0,
    )
    fossil = np.where(is_energy, rng.uniform(0.12, 0.98, n), 0.0)

    it_load = np.where(
        is_it,
        sized(
            {name: 20_000 if name == IT_SECTOR else 1.0 for name in SECTORS},
            0.35,
            0.55,
        ),
        0.0,
    )
    it_mult = {"Data Centers": 6.0, "Electronics": 1.4, "Software": 0.35}
    for name, mult in it_mult.items():
        it_load[industry == name] *= mult
    pue = np.zeros(n)
    if is_it.any():
        log_load = np.log(it_load[is_it])
        standardized = (log_load - log_load.mean()) / log_load.std()
        pue[is_it] = _clip(1.62 - 0.10 * standardized + rng.normal(0.0, 0.14, int(is_it.sum())), 1.08, 2.05)

    land = np.where(
        is_ag,
        sized(
            {name: 12_000 if name == AGRICULTURE_SECTOR else 1.0 for name in SECTORS},
            0.30,
            0.55,
        ),
        0.0,
    )
    fertilizer = np.where(is_ag, _clip(rng.normal(90.0, 45.0, n), 8.0, 280.0), 0.0)
    fertilizer[industry == "Crops"] *= 1.35
    livestock = np.zeros(n)
    livestock_draw = sized(
        {name: 8_000 if name == AGRICULTURE_SECTOR else 1.0 for name in SECTORS},
        0.25,
        0.60,
    )
    livestock[industry == "Livestock"] = livestock_draw[industry == "Livestock"]
    livestock[industry == "Mixed Farming"] = 0.45 * livestock_draw[industry == "Mixed Farming"]

    onsite = sized(
        {
            MANUFACTURING_SECTOR: 12_000,
            RETAIL_SECTOR: 200,
            ENERGY_SECTOR: 25_000,
            TRANSPORT_SECTOR: 1_500,
            AGRICULTURE_SECTOR: 300,
            IT_SECTOR: 4_000,
        },
        0.25,
        0.70,
    )
    onsite = np.where(_mask(sector, ZERO_OUTSIDE["Onsite_Generation_MWh"]), onsite, 0.0)
    steam = sized(
        {MANUFACTURING_SECTOR: 800_000, ENERGY_SECTOR: 500_000, **{name: 1.0 for name in SECTORS if name not in (MANUFACTURING_SECTOR, ENERGY_SECTOR)}},
        0.25,
        0.65,
    )
    steam = np.where(_mask(sector, ZERO_OUTSIDE["Steam_Purchased_GJ"]), steam, 0.0)

    renewable_loc = np.full(n, 0.24)
    renewable_loc[is_retail] = 0.34
    renewable_loc[is_it] = 0.42
    renewable_loc[is_mfg] = 0.18
    renewable = _clip(rng.normal(renewable_loc, 0.16), 0.01, 0.95)

    region = rng.choice(_REGIONS, size=n)
    price = np.array([_PRICE_USD_PER_MWH[name] for name in region]) * np.exp(rng.normal(0.0, 0.45, n))

    cold = np.zeros(n)
    cold[industry == "Grocery"] = rng.uniform(0.45, 0.95, n)[industry == "Grocery"]
    other_retail = is_retail & (industry != "Grocery")
    cold[other_retail] = rng.uniform(0.02, 0.22, n)[other_retail]
    cold[is_ag] = rng.uniform(0.04, 0.40, n)[is_ag]
    cold[is_mfg] = rng.uniform(0.0, 0.18, n)[is_mfg]

    suppliers = sized(
        {name: 400.0 for name in SECTORS},
        0.15,
        0.70,
    )
    distance = 450 * np.exp(rng.normal(0.0, 0.55, n))
    turnover = _clip(
        rng.normal(_by_sector({
            MANUFACTURING_SECTOR: 6.0,
            RETAIL_SECTOR: 8.0,
            ENERGY_SECTOR: 5.0,
            TRANSPORT_SECTOR: 7.0,
            AGRICULTURE_SECTOR: 4.0,
            IT_SECTOR: 6.5,
        }, sector), 3.5),
        0.4,
        None,
    )

    has_sbt = rng.random(n) < 0.55
    reduction = np.where(has_sbt, rng.uniform(18, 72, n), rng.uniform(0, 40, n))
    years_to_target = np.where(has_sbt, rng.uniform(5, 30, n), rng.uniform(2, 24, n))
    assurance = rng.choice(["Not assured", "Limited", "Reasonable"], size=n, p=[0.34, 0.42, 0.24])
    discloses = (rng.random(n) < 0.48).astype(int)
    strategy_spend = rng.uniform(0.0, 0.04, n)
    internal_price = rng.uniform(0.0, 140.0, n)
    internal_price[rng.random(n) < 0.35] = 0.0
    board = (rng.random(n) < 0.46).astype(int)

    female = _clip(rng.normal(32.0, 11.0, n), 6.0, 68.0)
    injury = _clip(
        rng.normal(2.2, 1.7, n)
        + np.where(is_mfg, 0.6, 0.0)
        + np.where(is_ag, 0.5, 0.0)
        + np.where(is_transport, 0.4, 0.0),
        0.05,
        None,
    )
    training = _clip(rng.normal(24.0, 10.0, n), 2.0, 80.0)
    turnover_pct = _clip(rng.normal(14.0, 6.0, n), 2.0, 45.0)
    union = _clip(
        rng.normal(0.22, 0.16, n) + np.where(is_mfg | is_transport, 0.08, 0.0),
        0.0,
        0.92,
    )
    local = _clip(rng.normal(0.40, 0.18, n), 0.02, 0.95)

    margin = _clip(
        rng.normal(_by_sector({
            MANUFACTURING_SECTOR: 0.09,
            RETAIL_SECTOR: 0.05,
            ENERGY_SECTOR: 0.12,
            TRANSPORT_SECTOR: 0.07,
            AGRICULTURE_SECTOR: 0.06,
            IT_SECTOR: 0.14,
        }, sector), 0.08),
        -0.18,
        0.42,
    )
    capex = _clip(rng.normal(0.06, 0.03, n), 0.005, 0.25)
    rd = _clip(
        rng.normal(0.02, 0.02, n) + np.where(is_it, 0.03, 0.0) + np.where(industry == "Chemicals", 0.02, 0.0),
        0.0,
        0.18,
    )
    debt = _clip(rng.normal(0.38, 0.16, n), 0.02, 0.92)
    env_capex = _clip(rng.uniform(0.0, 0.05, n), 0.0, 0.10)

    water = sized(
        {
            MANUFACTURING_SECTOR: 1.5e6,
            RETAIL_SECTOR: 4e5,
            ENERGY_SECTOR: 2e6,
            TRANSPORT_SECTOR: 1.2e5,
            AGRICULTURE_SECTOR: 3e6,
            IT_SECTOR: 2e5,
        },
        0.25,
        0.65,
    )
    waste = sized(
        {
            MANUFACTURING_SECTOR: 40_000,
            RETAIL_SECTOR: 18_000,
            ENERGY_SECTOR: 12_000,
            TRANSPORT_SECTOR: 6_000,
            AGRICULTURE_SECTOR: 9_000,
            IT_SECTOR: 2_000,
        },
        0.25,
        0.65,
    )
    waste_recycled = rng.uniform(0.05, 0.92, n)

    names = [
        f"{_ADJECTIVES[i % len(_ADJECTIVES)]} {_NOUNS[(i // len(_ADJECTIVES)) % len(_NOUNS)]} {industry[i]}"
        for i in range(n)
    ]
    frame = pd.DataFrame(
        {
            COMPANY_COL: [f"C{i + 1:03d}" for i in range(n)],
            COMPANY_NAME_COL: names,
            SECTOR_COL: sector,
            INDUSTRY_COL: industry,
            "Region": region,
            "Company_Age_Years": rng.integers(4, 90, n),
            "Publicly_Listed": (rng.random(n) < 0.70).astype(int),
            REVENUE_COL: revenue,
            "Employees": employees,
            "Total_Assets_USD_Millions": assets,
            "Operating_Sites": np.maximum(np.rint(sites), 1),
            "Floor_Area_m2": floor,
            "Purchased_Electricity_MWh": electricity,
            "Fuel_Consumption_GJ": fuel,
            "Renewable_Electricity_Share": renewable,
            "Onsite_Generation_MWh": onsite,
            "Energy_Price_USD_per_MWh": price,
            "Steam_Purchased_GJ": steam,
            "Process_Throughput_Tonnes": throughput,
            "Thermal_Efficiency_Percent": efficiency,
            "Material_Input_Tonnes": material,
            "Recycled_Input_Share": recycled,
            "Freight_Tonne_Km": freight,
            "Road_Freight_Share": road,
            "Air_Freight_Share": air,
            "Vehicle_Km": vehicle,
            "Average_Load_Factor": load,
            "Generation_MWh": generation,
            "Fossil_Generation_Share": fossil,
            "Data_Center_IT_Load_MWh": it_load,
            "Power_Usage_Effectiveness": pue,
            "Agricultural_Land_Ha": land,
            "Fertilizer_kg_per_Ha": fertilizer,
            "Livestock_Animal_Units": livestock,
            "Supplier_Count": np.maximum(suppliers, 5),
            "Average_Supplier_Distance_Km": distance,
            "Inventory_Turnover": turnover,
            "Cold_Chain_Share": cold,
            "Has_Science_Based_Target": has_sbt.astype(int),
            "Target_Reduction_Percent": reduction,
            "Years_to_Target": years_to_target,
            "Assurance_Level": assurance,
            "Discloses_Scope3": discloses,
            "Strategy_Spend_Share_of_Revenue": strategy_spend,
            "Internal_Carbon_Price_USD": internal_price,
            "Board_Climate_Oversight": board,
            "Female_Management_Percent": female,
            "Recordable_Injury_Rate": injury,
            "Training_Hours_per_Employee": training,
            "Voluntary_Turnover_Percent": turnover_pct,
            "Unionized_Workforce_Share": union,
            "Local_Sourcing_Share": local,
            "Operating_Margin": margin,
            "Capex_Share_of_Revenue": capex,
            "RD_Share_of_Revenue": rd,
            "Debt_to_Assets": debt,
            "Environmental_Capex_Share": env_capex,
            "Water_Withdrawal_m3": water,
            "Waste_Generated_Tonnes": waste,
            "Waste_Recycled_Share": waste_recycled,
        }
    )
    return frame


def _panel(companies: pd.DataFrame, years: tuple[int, ...], rng: np.random.Generator) -> pd.DataFrame:
    start = years[0]
    parts: list[pd.DataFrame] = []
    for year in years:
        part = companies.copy()
        part[YEAR_COL] = year
        factor = (1.03 ** (year - start)) * np.exp(rng.normal(0.0, 0.035, len(part)))
        for column in _SCALED_WITH_ACTIVITY:
            part[column] = part[column] * factor
        part["Company_Age_Years"] = part["Company_Age_Years"] + (year - start)
        part["Grid_Emission_Factor_t_per_MWh"] = part["Region"].map(_GRID_T_PER_MWH) * (
            1 - 0.012 * (year - start)
        )
        part["Energy_Price_USD_per_MWh"] = part["Energy_Price_USD_per_MWh"] * np.exp(
            rng.normal(0.0, 0.03, len(part))
        )
        parts.append(part)
    panel = pd.concat(parts, ignore_index=True)
    # Scaling keeps structural zeros at zero. Crop specialists stay at zero livestock.
    crops = panel[INDUSTRY_COL] == "Crops"
    panel.loc[crops, "Livestock_Animal_Units"] = 0.0
    return panel


def _shock_drivers(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Year-level movement in the columns that enter the emission formulas.

    Company-level traits such as targets and workforce stay fixed. Without this
    shock, five years of one company are copies, and a linear model can fit
    those traits instead of the physical drivers.
    """
    out = df.copy()
    n = len(out)
    quantity_columns = (
        "Purchased_Electricity_MWh",
        "Fuel_Consumption_GJ",
        "Process_Throughput_Tonnes",
        "Generation_MWh",
        "Vehicle_Km",
        "Data_Center_IT_Load_MWh",
        "Agricultural_Land_Ha",
        "Freight_Tonne_Km",
        "Floor_Area_m2",
    )
    for column in quantity_columns:
        shock = np.exp(rng.normal(0.0, 0.22, n))
        mask = out[column].to_numpy() > 0
        out.loc[mask, column] = out.loc[mask, column].to_numpy() * shock[mask]

    out["Thermal_Efficiency_Percent"] = _clip(
        out["Thermal_Efficiency_Percent"] + rng.normal(0.0, 5.0, n), 28.0, 92.0
    )
    out["Renewable_Electricity_Share"] = _clip(
        out["Renewable_Electricity_Share"] + rng.normal(0.0, 0.08, n), 0.01, 0.95
    )
    recycled = out["Recycled_Input_Share"].to_numpy(copy=True)
    recycled_mask = recycled > 0
    recycled[recycled_mask] = _clip(
        recycled[recycled_mask] + rng.normal(0.0, 0.08, int(recycled_mask.sum())), 0.01, 0.85
    )
    out["Recycled_Input_Share"] = recycled

    fossil = out["Fossil_Generation_Share"].to_numpy(copy=True)
    fossil_mask = fossil > 0
    fossil[fossil_mask] = _clip(
        fossil[fossil_mask] + rng.normal(0.0, 0.08, int(fossil_mask.sum())), 0.05, 0.99
    )
    out["Fossil_Generation_Share"] = fossil

    load = out["Average_Load_Factor"].to_numpy(copy=True)
    load_mask = load > 0
    load[load_mask] = _clip(load[load_mask] + rng.normal(0.0, 0.06, int(load_mask.sum())), 0.2, 0.95)
    out["Average_Load_Factor"] = load

    pue = out["Power_Usage_Effectiveness"].to_numpy(copy=True)
    pue_mask = pue > 0
    pue[pue_mask] = _clip(pue[pue_mask] + rng.normal(0.0, 0.08, int(pue_mask.sum())), 1.05, 2.1)
    out["Power_Usage_Effectiveness"] = pue

    cold = out["Cold_Chain_Share"].to_numpy(copy=True)
    cold_mask = cold > 0
    cold[cold_mask] = _clip(cold[cold_mask] + rng.normal(0.0, 0.05, int(cold_mask.sum())), 0.0, 0.98)
    out["Cold_Chain_Share"] = cold

    air = _clip(out["Air_Freight_Share"] + rng.normal(0.0, 0.03, n), 0.0, 0.75)
    out["Air_Freight_Share"] = air
    return out


# Annual totals are spread across the calendar. Amplitude and phase differ by
# column so two flows do not share one seasonal factor. Weekend multipliers
# differ by sector. Each column is then rescaled so its mean factor is 1.
_DAILY_FLOWS = (
    "Purchased_Electricity_MWh",
    "Fuel_Consumption_GJ",
    "Onsite_Generation_MWh",
    "Steam_Purchased_GJ",
    "Process_Throughput_Tonnes",
    "Material_Input_Tonnes",
    "Freight_Tonne_Km",
    "Vehicle_Km",
    "Generation_MWh",
    "Data_Center_IT_Load_MWh",
    "Water_Withdrawal_m3",
    "Waste_Generated_Tonnes",
)
# (amplitude, phase in radians, weekend multiplier by sector)
_FLOW_SEASON: dict[str, tuple[float, float, dict[str, float]]] = {
    "Purchased_Electricity_MWh": (
        0.18,
        0.4,
        {
            RETAIL_SECTOR: 1.20,
            IT_SECTOR: 0.90,
            MANUFACTURING_SECTOR: 0.55,
            ENERGY_SECTOR: 0.93,
            TRANSPORT_SECTOR: 0.74,
            AGRICULTURE_SECTOR: 0.86,
        },
    ),
    "Fuel_Consumption_GJ": (
        0.30,
        1.3,
        {
            MANUFACTURING_SECTOR: 0.48,
            TRANSPORT_SECTOR: 0.60,
            RETAIL_SECTOR: 0.82,
            ENERGY_SECTOR: 0.88,
            AGRICULTURE_SECTOR: 0.76,
            IT_SECTOR: 0.92,
        },
    ),
    "Onsite_Generation_MWh": (
        0.14,
        2.1,
        {
            MANUFACTURING_SECTOR: 0.60,
            ENERGY_SECTOR: 0.95,
            TRANSPORT_SECTOR: 0.70,
            IT_SECTOR: 0.88,
        },
    ),
    "Steam_Purchased_GJ": (
        0.22,
        0.9,
        {MANUFACTURING_SECTOR: 0.50, ENERGY_SECTOR: 0.90},
    ),
    "Process_Throughput_Tonnes": (
        0.12,
        2.6,
        {MANUFACTURING_SECTOR: 0.42},
    ),
    "Material_Input_Tonnes": (
        0.16,
        1.8,
        {MANUFACTURING_SECTOR: 0.45, AGRICULTURE_SECTOR: 0.70},
    ),
    "Freight_Tonne_Km": (
        0.20,
        0.2,
        {
            RETAIL_SECTOR: 0.78,
            MANUFACTURING_SECTOR: 0.58,
            TRANSPORT_SECTOR: 0.55,
            ENERGY_SECTOR: 0.80,
            AGRICULTURE_SECTOR: 0.72,
            IT_SECTOR: 0.84,
        },
    ),
    "Vehicle_Km": (0.15, 2.4, {TRANSPORT_SECTOR: 0.52}),
    "Generation_MWh": (0.26, 0.6, {ENERGY_SECTOR: 0.94}),
    "Data_Center_IT_Load_MWh": (0.10, 1.7, {IT_SECTOR: 0.86}),
    "Water_Withdrawal_m3": (
        0.24,
        2.8,
        {
            AGRICULTURE_SECTOR: 0.90,
            MANUFACTURING_SECTOR: 0.70,
            ENERGY_SECTOR: 0.92,
            RETAIL_SECTOR: 0.85,
            TRANSPORT_SECTOR: 0.80,
            IT_SECTOR: 0.88,
        },
    ),
    "Waste_Generated_Tonnes": (
        0.14,
        1.1,
        {
            RETAIL_SECTOR: 1.15,
            MANUFACTURING_SECTOR: 0.60,
            ENERGY_SECTOR: 0.85,
            TRANSPORT_SECTOR: 0.75,
            AGRICULTURE_SECTOR: 0.80,
            IT_SECTOR: 0.90,
        },
    ),
}
_DAILY_FLOW_NOISE = 0.12
_STORED_SIGNIFICANT_DIGITS = 4


def _mean_one_lognormal(rng: np.random.Generator, sigma: float, size: int) -> np.ndarray:
    """Lognormal shock whose expected value is 1."""
    return np.exp(rng.normal(-0.5 * sigma * sigma, sigma, size))


def _days_in_year(dates: pd.Series) -> np.ndarray:
    return np.where(pd.to_datetime(dates).dt.is_leap_year.to_numpy(), 366.0, 365.0)


def _seasonal_factor(
    column: str,
    sector: np.ndarray,
    theta: np.ndarray,
    weekend: np.ndarray,
) -> np.ndarray:
    amplitude, phase, weekend_by_sector = _FLOW_SEASON[column]
    factor = (1.0 + amplitude * np.cos(theta - phase)).astype(float)
    for name, weekend_value in weekend_by_sector.items():
        factor[(sector == name) & weekend] *= weekend_value
    for name in np.unique(sector):
        mask = sector == name
        factor[mask] = factor[mask] / factor[mask].mean()
    return factor


def _jitter_positive(
    values: np.ndarray,
    sigma: float,
    low: float,
    high: float,
    rng: np.random.Generator,
) -> np.ndarray:
    out = np.array(values, dtype=float, copy=True)
    mask = out > 0
    if mask.any():
        out[mask] = _clip(out[mask] + rng.normal(0.0, sigma, int(mask.sum())), low, high)
    return out


def _expand_to_days(panel: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One row per company per calendar day. Annual flows become that day's amount."""
    parts: list[pd.DataFrame] = []
    for year, part in panel.groupby(YEAR_COL, sort=True):
        part = part.reset_index(drop=True)
        dates = pd.date_range(f"{int(year)}-01-01", f"{int(year)}-12-31", freq="D")
        n_companies = len(part)
        n_days = len(dates)
        company_index = np.repeat(np.arange(n_companies), n_days)
        day_index = np.tile(np.arange(n_days), n_companies)
        block = part.iloc[company_index].reset_index(drop=True)
        day_dates = dates[day_index]
        block[DATE_COL] = day_dates.strftime("%Y-%m-%d")
        theta = 2.0 * np.pi * (day_dates.day_of_year.to_numpy() - 1) / 365.25
        weekend = day_dates.day_of_week.to_numpy() >= 5
        sector = block[SECTOR_COL].to_numpy()
        for column in _DAILY_FLOWS:
            annual = block[column].to_numpy(dtype=float)
            active = annual > 0
            factor = _seasonal_factor(column, sector, theta, weekend)
            factor = factor * _mean_one_lognormal(rng, _DAILY_FLOW_NOISE, len(block))
            daily = np.where(active, annual / n_days * factor, 0.0)
            block[column] = daily
        block["Thermal_Efficiency_Percent"] = _clip(
            block["Thermal_Efficiency_Percent"].to_numpy(dtype=float)
            + rng.normal(0.0, 2.5, len(block)),
            28.0,
            92.0,
        )
        block["Renewable_Electricity_Share"] = _clip(
            block["Renewable_Electricity_Share"].to_numpy(dtype=float)
            + rng.normal(0.0, 0.03, len(block)),
            0.01,
            0.95,
        )
        for column, sigma, low, high in (
            ("Recycled_Input_Share", 0.035, 0.01, 0.85),
            ("Fossil_Generation_Share", 0.035, 0.05, 0.99),
            ("Average_Load_Factor", 0.03, 0.2, 0.95),
            ("Power_Usage_Effectiveness", 0.035, 1.05, 2.1),
            ("Cold_Chain_Share", 0.025, 0.0, 0.98),
        ):
            block[column] = _jitter_positive(
                block[column].to_numpy(dtype=float), sigma, low, high, rng
            )
        air = _clip(
            block["Air_Freight_Share"].to_numpy(dtype=float) + rng.normal(0.0, 0.015, len(block)),
            0.0,
            0.75,
        )
        road = block["Road_Freight_Share"].to_numpy(dtype=float)
        total = road + air
        scale = np.where(total > 0.97, 0.97 / total, 1.0)
        block["Road_Freight_Share"] = road * scale
        block["Air_Freight_Share"] = air * scale
        parts.append(block)
    return pd.concat(parts, ignore_index=True)


def _round_significant(values: np.ndarray, digits: int = _STORED_SIGNIFICANT_DIGITS) -> np.ndarray:
    """Round each nonzero value to ``digits`` significant figures. Zeros stay zero."""
    out = np.array(values, dtype=float, copy=True)
    if not np.isfinite(out).all():
        raise ValueError("Cannot round a non-finite dataset value.")
    nonzero = out != 0.0
    if not nonzero.any():
        return out
    exponents = np.floor(np.log10(np.abs(out[nonzero]))).astype(int)
    scale = np.ones(out.shape, dtype=float)
    scale[nonzero] = np.power(10.0, (digits - 1 - exponents).astype(float))
    rounded = np.round(out * scale) / scale
    rounded[~nonzero] = 0.0
    return rounded


def _add_emissions(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = _expand_to_days(_shock_drivers(df, rng), rng)
    sector = out[SECTOR_COL].to_numpy()
    industry = out[INDUSTRY_COL].to_numpy()
    revenue = out[REVENUE_COL].to_numpy()
    base = np.array([_LOG_INTENSITY_BASE[(s, i)] for s, i in zip(sector, industry)])
    log_intensity = base.astype(float).copy()

    def rate(column: str) -> np.ndarray:
        return out[column].to_numpy() / revenue

    def centered_log(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        positive = np.maximum(values[mask], 1e-9)
        return np.log(positive / np.median(positive))

    mfg = sector == MANUFACTURING_SECTOR
    log_intensity[mfg] += (
        0.65 * centered_log(rate("Process_Throughput_Tonnes"), mfg)
        + 0.55 * centered_log(rate("Fuel_Consumption_GJ"), mfg)
        - 2.2 * (
            out.loc[mfg, "Thermal_Efficiency_Percent"].to_numpy() / 100
            - np.median(out.loc[mfg, "Thermal_Efficiency_Percent"].to_numpy() / 100)
        )
        - 1.5 * (
            out.loc[mfg, "Recycled_Input_Share"].to_numpy()
            - np.median(out.loc[mfg, "Recycled_Input_Share"].to_numpy())
        )
    )

    retail = sector == RETAIL_SECTOR
    log_intensity[retail] += (
        0.85 * centered_log(rate("Purchased_Electricity_MWh"), retail)
        + 0.45 * centered_log(rate("Floor_Area_m2"), retail)
        + 1.60 * centered_log(out["Grid_Emission_Factor_t_per_MWh"].to_numpy(), retail)
        - 1.80 * (
            out.loc[retail, "Renewable_Electricity_Share"].to_numpy()
            - np.median(out.loc[retail, "Renewable_Electricity_Share"].to_numpy())
        )
        + 0.55 * (
            out.loc[retail, "Cold_Chain_Share"].to_numpy()
            - np.median(out.loc[retail, "Cold_Chain_Share"].to_numpy())
        )
    )

    energy = sector == ENERGY_SECTOR
    log_intensity[energy] += (
        0.75 * centered_log(rate("Generation_MWh"), energy)
        + 1.40 * (
            out.loc[energy, "Fossil_Generation_Share"].to_numpy()
            - np.median(out.loc[energy, "Fossil_Generation_Share"].to_numpy())
        )
        - 0.40 * (
            out.loc[energy, "Renewable_Electricity_Share"].to_numpy()
            - np.median(out.loc[energy, "Renewable_Electricity_Share"].to_numpy())
        )
    )

    transport = sector == TRANSPORT_SECTOR
    log_intensity[transport] += (
        0.70 * centered_log(rate("Vehicle_Km"), transport)
        - 1.20 * (
            out.loc[transport, "Average_Load_Factor"].to_numpy()
            - np.median(out.loc[transport, "Average_Load_Factor"].to_numpy())
        )
        + 1.10 * (
            out.loc[transport, "Air_Freight_Share"].to_numpy()
            - np.median(out.loc[transport, "Air_Freight_Share"].to_numpy())
        )
    )

    agriculture = sector == AGRICULTURE_SECTOR
    animal_rate = rate("Livestock_Animal_Units")
    animal_term = np.log1p(animal_rate[agriculture])
    animal_term = animal_term - np.median(animal_term)
    log_intensity[agriculture] += (
        0.55 * centered_log(rate("Agricultural_Land_Ha"), agriculture)
        + 0.35 * centered_log(out["Fertilizer_kg_per_Ha"].to_numpy(), agriculture)
        + 0.45 * animal_term
    )

    tech = sector == IT_SECTOR
    log_intensity[tech] += (
        0.75 * centered_log(rate("Data_Center_IT_Load_MWh"), tech)
        + 0.90 * (
            out.loc[tech, "Power_Usage_Effectiveness"].to_numpy()
            - np.median(out.loc[tech, "Power_Usage_Effectiveness"].to_numpy())
        )
        + 1.20 * centered_log(out["Grid_Emission_Factor_t_per_MWh"].to_numpy(), tech)
        - 1.40 * (
            out.loc[tech, "Renewable_Electricity_Share"].to_numpy()
            - np.median(out.loc[tech, "Renewable_Electricity_Share"].to_numpy())
        )
    )

    log_intensity += rng.normal(0.0, 0.06, len(out))
    # The formula's level is an annual intensity. Store the day's tonnes, and
    # keep intensity as that day scaled back up to a full year.
    intensity = np.exp(log_intensity)
    operational = intensity * revenue / _days_in_year(out[DATE_COL])

    share = np.full(len(out), 0.50)
    share[mfg] = 0.88
    share[retail] = 0.12
    share[energy] = 0.93
    share[transport] = 0.90
    share[agriculture] = 0.78
    share[tech] = 0.08
    share = _clip(share + rng.normal(0.0, 0.015, len(out)), 0.02, 0.98)

    out[SCOPE1_COL] = operational * share
    out[SCOPE2_COL] = operational * (1.0 - share)
    out[OPERATIONAL_COL] = operational
    out[INTENSITY_COL] = intensity
    return out


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    integer_columns = [
        "Employees",
        "Operating_Sites",
        "Company_Age_Years",
        "Publicly_Listed",
        "Has_Science_Based_Target",
        "Discloses_Scope3",
        "Board_Climate_Oversight",
        "Supplier_Count",
        YEAR_COL,
    ]
    for column in integer_columns:
        out[column] = np.rint(out[column]).astype(int)
    out["Employees"] = np.maximum(out["Employees"], 15)
    out["Operating_Sites"] = np.maximum(out["Operating_Sites"], 1)
    out["Supplier_Count"] = np.maximum(out["Supplier_Count"], 5)
    out[REVENUE_COL] = np.maximum(out[REVENUE_COL], 5.0)
    out[INTENSITY_COL] = out[OPERATIONAL_COL] * _days_in_year(out[DATE_COL]) / out[REVENUE_COL]
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            out[column] = _round_significant(out[column].to_numpy(dtype=float))
    columns = [
        *ID_COLS,
        *operational_feature_names(),
        SCOPE1_COL,
        SCOPE2_COL,
        OPERATIONAL_COL,
        INTENSITY_COL,
    ]
    missing = [column for column in columns if column not in out.columns]
    if missing:
        raise ValueError(f"Generator did not fill {missing}.")
    return out[columns].sort_values([COMPANY_COL, DATE_COL]).reset_index(drop=True)


def build_dataset(
    n_per_industry: int = COMPANIES_PER_INDUSTRY,
    years: tuple[int, ...] = DATASET_YEARS,
    seed: int = DATASET_SEED,
) -> pd.DataFrame:
    """One row per company per calendar day. Sector and industry stay fixed."""
    rng = np.random.default_rng(seed)
    companies = _company_frame(rng, n_per_industry)
    panel = _panel(companies, years, rng)
    return _finalize(_add_emissions(panel, rng))


def numeric_model_features(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in operational_feature_names()
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column])
    ]


def top_correlations(df: pd.DataFrame, k: int = 8) -> list[tuple[str, str, float]]:
    columns = numeric_model_features(df)
    corr = np.array(df[columns].corr().abs().to_numpy(), dtype=float, copy=True)
    np.fill_diagonal(corr, 0.0)
    pairs: list[tuple[str, str, float]] = []
    # Each unordered pair once: walk the upper triangle.
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = corr[i, j]
            if np.isnan(value):
                continue
            pairs.append((columns[i], columns[j], float(value)))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:k]


def _applies_to(name: str) -> str:
    allowed = ZERO_OUTSIDE.get(name)
    if allowed is None:
        return "All"
    return "; ".join(sector for sector in SECTORS if sector in allowed)


def feature_dictionary_frame() -> pd.DataFrame:
    # The two targets are computed after the train/test split, so they are not
    # columns of the CSV. Scope totals and intensity are stored and documented.
    known = (set(ID_COLS) | set(operational_feature_names()) | set(LEAKAGE_COLS)) - {
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    }
    if set(_DETAILS) != known:
        missing = known - set(_DETAILS)
        extra = set(_DETAILS) - known
        raise ValueError(f"Feature dictionary drift. Missing {missing}. Extra {extra}.")
    group_of = {
        column: group for group, columns in FEATURE_GROUPS.items() for column in columns
    }
    rows = []
    stored_labels = [
        column
        for column in LEAKAGE_COLS
        if column not in (REGRESSION_TARGET, CLASSIFICATION_TARGET)
    ]
    ordered = [*ID_COLS, *operational_feature_names(), *stored_labels]
    for name in ordered:
        unit, description = _DETAILS[name]
        if name in ID_COLS:
            group, role = "identifier", "identifier"
        elif name in LEAKAGE_COLS:
            group, role = "label", "leakage"
        else:
            group, role = group_of[name], "feature"
        rows.append(
            {
                "column": name,
                "group": group,
                "unit": unit,
                "applies_to": _applies_to(name),
                "role": role,
                "description": description,
            }
        )
    return pd.DataFrame(rows)


def validate_dataset(df: pd.DataFrame) -> dict[str, float | str]:
    """Raise if the file is missing features, copies a column, or ignores sector."""
    features = operational_feature_names()
    if len(features) < MIN_OPERATIONAL_FEATURES:
        raise ValueError(f"Need at least {MIN_OPERATIONAL_FEATURES} features, found {len(features)}.")
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing features: {missing}.")

    numeric = numeric_model_features(df)
    constant = [column for column in numeric if df[column].nunique(dropna=False) < 2]
    if constant:
        raise ValueError(f"Constant numeric features: {constant}.")
    pairs = top_correlations(df, k=8)
    if pairs and pairs[0][2] > MAX_FEATURE_CORRELATION:
        rendered = ", ".join(f"{a} & {b} ({value:.3f})" for a, b, value in pairs)
        raise ValueError(
            f"Numeric features are not distinguishable. Highest |correlations|: {rendered}."
        )

    sector_n = df.groupby(COMPANY_COL)[SECTOR_COL].nunique()
    industry_n = df.groupby(COMPANY_COL)[INDUSTRY_COL].nunique()
    if sector_n.max() != 1 or industry_n.max() != 1:
        raise ValueError("Sector and industry must be constant inside each company.")
    n_days = _assert_complete_calendar(df)

    retail = df[SECTOR_COL] == RETAIL_SECTOR
    manufacturing = df[SECTOR_COL] == MANUFACTURING_SECTOR
    for col, sectors in ZERO_OUTSIDE.items():
        if df.loc[~df[SECTOR_COL].isin(sectors), col].ne(0).any():
            raise ValueError(f"{col} has nonzero observations outside its applicable sectors.")
    # The stored measurements were rounded independently to four significant digits.
    if not np.allclose(df[SCOPE1_COL] + df[SCOPE2_COL], df[OPERATIONAL_COL], rtol=0.0015, atol=0):
        raise ValueError("The scope components must sum to operational emissions.")
    expected_intensity = df[OPERATIONAL_COL] * _days_in_year(df[DATE_COL]) / df[REVENUE_COL]
    if not np.allclose(expected_intensity, df[INTENSITY_COL], rtol=0.0015, atol=0):
        raise ValueError("Intensity must agree with annualized daily emissions per unit of revenue.")
    crops = df[INDUSTRY_COL] == "Crops"
    if not (df.loc[crops, "Livestock_Animal_Units"] == 0).all():
        raise ValueError("Crop specialists must not carry livestock.")

    intensity = df[INTENSITY_COL]
    manufacturing_intensity = float(intensity[manufacturing].median())
    retail_intensity = float(intensity[retail].median())
    ratio = manufacturing_intensity / retail_intensity
    if ratio < 10:
        raise ValueError(
            f"Heavy manufacturing intensity must be at least 10x retail; ratio is {ratio:.2f}."
        )

    retail_cut = float(intensity[retail].quantile(HIGH_EMITTER_TRAIN_QUANTILE))
    manufacturing_tonnes = float(df.loc[manufacturing, OPERATIONAL_COL].median())
    comparable = df.loc[
        retail
        & (intensity > retail_cut)
        & (df[OPERATIONAL_COL] < manufacturing_tonnes)
    ]
    if comparable.empty:
        raise ValueError(
            "Expected a high-intensity retailer whose absolute tonnes sit below a typical mill."
        )

    if (df[REVENUE_COL] <= 0).any() or (df[OPERATIONAL_COL] <= 0).any():
        raise ValueError("Revenue and operational emissions must be positive.")
    if df[features + [SCOPE1_COL, SCOPE2_COL, OPERATIONAL_COL, INTENSITY_COL]].isna().any().any():
        raise ValueError("Features and emission columns must not contain missing values.")

    return {
        "n_rows": float(len(df)),
        "n_companies": float(df[COMPANY_COL].nunique()),
        "n_days": float(n_days),
        "n_features": float(len(features)),
        "max_abs_correlation": pairs[0][2],
        "max_abs_correlation_pair": f"{pairs[0][0]} & {pairs[0][1]}",
        "manufacturing_to_retail_intensity_ratio": ratio,
    }


def _assert_complete_calendar(df: pd.DataFrame) -> int:
    """Check that every company has each calendar day once and return the day count."""
    if DATE_COL not in df.columns:
        raise ValueError("Dataset must include Date, with one row per company per day.")
    dates = pd.to_datetime(df[DATE_COL], errors="coerce", format="mixed").dt.normalize()
    if dates.isna().any():
        raise ValueError("Date must be a calendar date.")
    if not np.array_equal(dates.dt.year.to_numpy(), df[YEAR_COL].to_numpy()):
        raise ValueError("Reporting_Year must match the calendar year of Date.")
    expected = {
        int(year): len(pd.date_range(f"{int(year)}-01-01", f"{int(year)}-12-31"))
        for year in pd.unique(df[YEAR_COL])
    }
    counted = (
        dates.groupby([df[COMPANY_COL], df[YEAR_COL]], sort=False)
        .agg(["size", "nunique"])
        .reset_index()
    )
    for row in counted.itertuples(index=False):
        company, year, size, nunique = row
        wanted = expected[int(year)]
        if int(size) != wanted or int(nunique) != wanted:
            raise ValueError(
                f"{company} {int(year)} has {int(nunique)} distinct dates "
                f"({int(size)} rows); expected {wanted} calendar days."
            )
    years_per_company = df.groupby(COMPANY_COL)[YEAR_COL].nunique()
    if int(years_per_company.min()) != len(expected):
        raise ValueError("Every company must appear in every reporting year.")
    return int(dates.nunique())


def _format_number(value: float) -> str:
    if not np.isfinite(value):
        raise ValueError("Cannot write a non-finite dataset value.")
    if value == 0.0:
        return "0"
    return np.format_float_positional(float(value), unique=True, trim="-")


def _write_compact_csv(df: pd.DataFrame, path: Path) -> None:
    """Write floats with their shortest round-trip form so the daily file stays readable."""
    formatted = df.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = [
                _format_number(value) for value in formatted[column].to_numpy(dtype=float)
            ]
    formatted.to_csv(path, index=False)


def write_dataset(df: pd.DataFrame) -> None:
    FULL_DATA.parent.mkdir(parents=True, exist_ok=True)
    FEATURE_DICTIONARY.parent.mkdir(parents=True, exist_ok=True)
    _write_compact_csv(df, FULL_DATA)
    feature_dictionary_frame().to_csv(FEATURE_DICTIONARY, index=False)
