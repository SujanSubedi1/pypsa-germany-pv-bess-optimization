
# -*- coding: utf-8 -*-
"""
Project: Optimal Sizing and Techno-Economic Assessment
of Battery Energy Storage Systems in Germany

Stage 4: Battery Capacity Sizing and Optimization
Author: Sujan Subedi

Tools: Python, PyPSA, Linopy, HiGHS
"""


# %% 1. Import libraries

import pypsa
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# %% 2. Define project directory

print("\nSTAGE 4 STARTED")

project_folder = Path(__file__).resolve().parents[1]

file_path = project_folder / "results" / "cleaned_prices_2025.csv"

results_folder = project_folder / "results"
figures_folder = project_folder / "figures"

results_folder.mkdir(exist_ok=True)
figures_folder.mkdir(exist_ok=True)

print("Dataset location:", file_path)
print("File exists:", file_path.exists())

if not file_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {file_path}"
    )


# %% 3. Define battery sizing scenarios

POWER_OPTIONS = [2.5, 5.0, 10.0]

DURATIONS = [1, 2, 4]

GRID_POWER = 10.0

REFERENCE_POWER = 5.0

ROUND_TRIP_EFFICIENCY = 0.90

ETA = np.sqrt(ROUND_TRIP_EFFICIENCY)

DT = 1.0

DISCOUNT_RATE = 0.07

LIFETIME = 15

MIP_GAP = 0.0001

# False: solve three representative configurations
# and scale the results proportionally.
#
# True: independently optimize all nine scenarios.

DIRECT_SOLVE_ALL = False


# %% 4. Load historical electricity prices

df = pd.read_csv(
    file_path,
    parse_dates=["Timestamp_UTC"],
    index_col="Timestamp_UTC"
)

prices = df["Price_EUR_MWh"].astype(float)

prices.index = prices.index.rename("snapshot")

snapshots = prices.index

expected_index = pd.date_range(
    start="2024-12-31 23:00",
    periods=8760,
    freq="h",
    name="snapshot"
)

assert snapshots.equals(expected_index), (
    "Unexpected or missing timestamps"
)

assert np.isfinite(prices).all(), (
    "Invalid electricity price values"
)

assert max(POWER_OPTIONS + [REFERENCE_POWER]) <= GRID_POWER

print("\nELECTRICITY MARKET DATA")
print("-" * 60)

print(f"Total observations: {len(prices)}")
print(f"Average price: {prices.mean():.2f} EUR/MWh")
print(f"Minimum price: {prices.min():.2f} EUR/MWh")
print(f"Maximum price: {prices.max():.2f} EUR/MWh")
print(f"Negative-price hours: {(prices < 0).sum()}")

print("PyPSA version:", pypsa.__version__)


# %% 5. Define battery optimization function

def optimize_battery(prices, power, duration):

    energy = power * duration

    if power <= 0 or duration <= 0 or power > GRID_POWER:
        raise ValueError("Invalid battery configuration")

    print("\n" + "=" * 60)

    print(
        f"Optimizing {power:g} MW / "
        f"{energy:g} MWh battery",
        flush=True
    )

    print("=" * 60)

    # Initialize PyPSA network

    n = pypsa.Network()

    n.set_snapshots(prices.index)

    n.snapshot_weightings.loc[:, :] = DT

    # Define energy carriers

    n.add("Carrier", "electricity")

    n.add("Carrier", "battery")

    # Add electricity bus

    n.add(
        "Bus",
        "electricity",
        carrier="electricity"
    )

    # Add external electricity market

    n.add(
        "Generator",
        "market",
        bus="electricity",
        carrier="electricity",
        p_nom=GRID_POWER,
        p_min_pu=-1.0,
        p_max_pu=1.0,
        marginal_cost=prices
    )

    # Define final battery state of charge

    terminal_soc = pd.Series(
        np.nan,
        index=prices.index
    )

    terminal_soc.iloc[-1] = 0.0

    # Add battery storage

    n.add(
        "StorageUnit",
        "battery",
        bus="electricity",
        carrier="battery",

        p_nom=power,
        max_hours=duration,

        p_min_pu=-1.0,
        p_max_pu=1.0,

        efficiency_store=ETA,
        efficiency_dispatch=ETA,

        standing_loss=0.0,
        marginal_cost=0.0,

        state_of_charge_initial=0.0,
        state_of_charge_set=terminal_soc,

        cyclic_state_of_charge=False
    )


    # -------------------------------------------
    # Prevent simultaneous charging/discharging
    # -------------------------------------------

    def prevent_simultaneous_operation(network, sns):

        model = network.model

        selected_prices = prices.loc[sns]

        risky_hours = selected_prices.index[
            selected_prices <= 0
        ].rename("snapshot")

        if len(risky_hours) == 0:
            return

        charge = model.variables[
            "StorageUnit-p_store"
        ]

        discharge = model.variables[
            "StorageUnit-p_dispatch"
        ]

        charge_dim = next(
            d for d in charge.dims
            if d != "snapshot"
        )

        discharge_dim = next(
            d for d in discharge.dims
            if d != "snapshot"
        )

        charge = charge.sel({
            charge_dim: "battery",
            "snapshot": risky_hours
        })

        discharge = discharge.sel({
            discharge_dim: "battery",
            "snapshot": risky_hours
        })

        operating_mode = model.add_variables(
            binary=True,
            coords=[risky_hours],
            name="battery_operating_mode"
        )

        model.add_constraints(
            charge <= power * operating_mode,
            name="battery_charge_mode"
        )

        model.add_constraints(
            discharge <= power * (1 - operating_mode),
            name="battery_discharge_mode"
        )


    # -------------------------------------------
    # Solve optimization problem
    # -------------------------------------------

    status, condition = n.optimize(
        solver_name="highs",

        extra_functionality=
            prevent_simultaneous_operation,

        solver_options={
            "mip_rel_gap": MIP_GAP
        }
    )

    if status != "ok" or condition != "optimal":

        raise RuntimeError(
            f"Optimization failed: {status}, {condition}"
        )


    # -------------------------------------------
    # Extract optimized results
    # -------------------------------------------

    charging = n.storage_units_t.p_store["battery"]

    discharging = (
        n.storage_units_t.p_dispatch["battery"]
    )

    soc = (
        n.storage_units_t.state_of_charge["battery"]
    )

    market_power = n.generators_t.p["market"]

    market_import = market_power.clip(lower=0)

    market_export = (-market_power).clip(lower=0)


    # -------------------------------------------
    # Calculate annual performance
    # -------------------------------------------

    energy_purchased = (
        market_import * DT
    ).sum()

    energy_sold = (
        market_export * DT
    ).sum()

    purchase_cost = (
        market_import * prices * DT
    ).sum()

    sales_revenue = (
        market_export * prices * DT
    ).sum()

    annual_margin = sales_revenue - purchase_cost


    # -------------------------------------------
    # Model validation
    # -------------------------------------------

    tol = 1e-5

    assert np.allclose(
        market_power + discharging - charging,
        0,
        atol=tol,
        rtol=0
    ), "Power balance failed"

    assert (charging >= -tol).all()

    assert (discharging >= -tol).all()

    assert (
        charging <= power + tol
    ).all()

    assert (
        discharging <= power + tol
    ).all()

    assert (soc >= -tol).all()

    assert (
        soc <= energy + tol
    ).all()

    assert (
        market_power.abs() <= GRID_POWER + tol
    ).all()

    assert not (
        (charging > tol)
        & (discharging > tol)
    ).any(), "Simultaneous operation detected"

    previous_soc = soc.shift(
        1,
        fill_value=0.0
    )

    expected_soc = (
        previous_soc
        + ETA * charging * DT
        - discharging * DT / ETA
    )

    assert np.allclose(
        soc,
        expected_soc,
        atol=tol,
        rtol=0
    )

    assert abs(soc.iloc[-1]) <= tol

    assert np.isclose(
        annual_margin,
        -n.objective,
        atol=0.01,
        rtol=1e-8
    )

    assert np.isclose(
        energy_sold,
        energy_purchased * ROUND_TRIP_EFFICIENCY,
        atol=0.01,
        rtol=1e-7
    )

    print("Model validation passed.")

    print(
        f"Annual arbitrage margin: "
        f"EUR {annual_margin:,.2f}"
    )

    return {

        "Energy_Purchased_MWh": energy_purchased,

        "Energy_Sold_MWh": energy_sold,

        "Purchase_Cost_EUR": purchase_cost,

        "Sales_Revenue_EUR": sales_revenue,

        "Annual_Margin_EUR": annual_margin
    }


# %% 6. Define economic performance function

def calculate_metrics(
    raw,
    power,
    duration,
    scaling_factor=1.0,
    method="PyPSA solve"
):

    energy = power * duration

    energy_purchased = (
        raw["Energy_Purchased_MWh"]
        * scaling_factor
    )

    energy_sold = (
        raw["Energy_Sold_MWh"]
        * scaling_factor
    )

    purchase_cost = (
        raw["Purchase_Cost_EUR"]
        * scaling_factor
    )

    sales_revenue = (
        raw["Sales_Revenue_EUR"]
        * scaling_factor
    )

    annual_margin = (
        raw["Annual_Margin_EUR"]
        * scaling_factor
    )

    energy_losses = (
        energy_purchased - energy_sold
    )

    equivalent_cycles = (
        energy_sold / ETA / energy
    )

    margin_per_MW = annual_margin / power

    margin_per_MWh = annual_margin / energy

    average_purchase_price = (
        purchase_cost / energy_purchased
        if energy_purchased > 0 else np.nan
    )

    average_selling_price = (
        sales_revenue / energy_sold
        if energy_sold > 0 else np.nan
    )

    # Present value factor for annual cash flows

    annuity_factor = (
        1 - (1 + DISCOUNT_RATE)**(-LIFETIME)
    ) / DISCOUNT_RATE

    # Illustrative break-even CAPEX
    # Excludes all other operating costs,
    # degradation, replacements and taxes.

    break_even_capex = (
        annual_margin * annuity_factor
    )

    break_even_capex_per_kWh = (
        break_even_capex / (energy * 1000)
    )

    return {

        "Power_MW": power,

        "Capacity_MWh": energy,

        "Duration_h": duration,

        "Method": method,

        "Energy_Purchased_MWh": energy_purchased,

        "Energy_Sold_MWh": energy_sold,

        "Energy_Losses_MWh": energy_losses,

        "Purchase_Cost_EUR": purchase_cost,

        "Sales_Revenue_EUR": sales_revenue,

        "Annual_Margin_EUR": annual_margin,

        "Equivalent_Full_Cycles": equivalent_cycles,

        "Average_Purchase_Price_EUR_MWh":
            average_purchase_price,

        "Average_Selling_Price_EUR_MWh":
            average_selling_price,

        "Margin_per_MW_EUR_year": margin_per_MW,

        "Margin_per_MWh_EUR_year": margin_per_MWh,

        "Break_even_CAPEX_EUR": break_even_capex,

        "Break_even_CAPEX_EUR_per_kWh":
            break_even_capex_per_kWh
    }


# %% 7. EXECUTE battery sizing optimization

# This section executes automatically.
# No main() function is required.

print("\nSTARTING BATTERY SIZING ANALYSIS")

print("Number of scenarios:",
      len(POWER_OPTIONS) * len(DURATIONS))

all_results = []

for duration in DURATIONS:

    if not DIRECT_SOLVE_ALL:

        reference_results = optimize_battery(
            prices,
            REFERENCE_POWER,
            duration
        )

    for power in POWER_OPTIONS:

        if DIRECT_SOLVE_ALL:

            raw_results = optimize_battery(
                prices,
                power,
                duration
            )

            scaling_factor = 1.0

            method = "PyPSA solve"

        else:

            raw_results = reference_results

            scaling_factor = power / REFERENCE_POWER

            if power == REFERENCE_POWER:

                method = "PyPSA solve"

            else:

                method = "Scaled PyPSA solution"

        scenario = calculate_metrics(
            raw_results,
            power,
            duration,
            scaling_factor,
            method
        )

        all_results.append(scenario)

        print(
            f"Completed: {power:g} MW / "
            f"{power * duration:g} MWh"
        )

        print(
            f"Annual margin: EUR "
            f"{scenario['Annual_Margin_EUR']:,.2f}"
        )

        # Save intermediate results after each scenario

        pd.DataFrame(all_results).to_csv(
            results_folder / "battery_sizing_2025.csv",
            index=False
        )


# %% 8. Combine all scenario results

sizing_results = pd.DataFrame(all_results)

sizing_results = sizing_results.sort_values(
    ["Power_MW", "Duration_h"]
).reset_index(drop=True)

sizing_results.to_csv(
    results_folder / "battery_sizing_2025.csv",
    index=False
)

print("\n" + "=" * 70)
print("BATTERY SIZING RESULTS")
print("=" * 70)

display_columns = [

    "Power_MW",

    "Capacity_MWh",

    "Duration_h",

    "Annual_Margin_EUR",

    "Margin_per_MWh_EUR_year",

    "Equivalent_Full_Cycles",

    "Break_even_CAPEX_EUR_per_kWh"
]

print(
    sizing_results[display_columns]
    .round(2)
    .to_string(index=False)
)


# %% 9. Verify Stage 3 base configuration

base_case = sizing_results[
    (sizing_results["Power_MW"] == 5)
    & (sizing_results["Duration_h"] == 2)
]

print("\nBASE CASE: 5 MW / 10 MWh")
print("-" * 60)

print(
    base_case[display_columns]
    .round(2)
    .to_string(index=False)
)


# %% 10. Identify highest operating margin

best_margin = sizing_results.loc[
    sizing_results["Annual_Margin_EUR"].idxmax()
]

print("\nHIGHEST ANNUAL OPERATING MARGIN")
print("-" * 60)

print(best_margin.round(2) if False
      else best_margin.to_string())

print(
    "\nNote: Highest operating margin does not "
    "necessarily mean highest NPV."
)


# %% 11. Configure plotting style

plt.rcParams.update({

    "font.size": 11,

    "axes.titlesize": 13,

    "axes.labelsize": 11,

    "figure.dpi": 120,

    "axes.spines.top": False,

    "axes.spines.right": False
})


# %% 12. Figure 1: Annual arbitrage margin heatmap

margin_heatmap = sizing_results.pivot(

    index="Power_MW",

    columns="Duration_h",

    values="Annual_Margin_EUR"

) / 1000

fig, ax = plt.subplots(
    figsize=(9, 6)
)

image = ax.imshow(
    margin_heatmap.values,
    cmap="viridis",
    aspect="auto"
)

ax.set_xticks(
    np.arange(len(margin_heatmap.columns))
)

ax.set_xticklabels([
    f"{h:g} h"
    for h in margin_heatmap.columns
])

ax.set_yticks(
    np.arange(len(margin_heatmap.index))
)

ax.set_yticklabels(
    margin_heatmap.index
)

for i in range(len(margin_heatmap.index)):

    for j in range(len(margin_heatmap.columns)):

        value = margin_heatmap.iloc[i, j]

        color = (
            "black"
            if image.norm(value) > 0.65
            else "white"
        )

        ax.text(
            j, i,
            f"{value:.1f}",
            ha="center",
            va="center",
            color=color,
            fontweight="bold"
        )

ax.set_xlabel("Storage Duration")

ax.set_ylabel("Battery Power (MW)")

ax.set_title(
    "Annual Battery Arbitrage Margin - 2025"
)

fig.colorbar(
    image,
    ax=ax,
    label="Annual Margin (kEUR/year)"
)

plt.tight_layout()

fig.savefig(
    figures_folder / "13_sizing_annual_margin.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 13. Figure 2: Break-even CAPEX heatmap

capex_heatmap = sizing_results.pivot(

    index="Power_MW",

    columns="Duration_h",

    values="Break_even_CAPEX_EUR_per_kWh"
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

image = ax.imshow(
    capex_heatmap.values,
    cmap="viridis",
    aspect="auto"
)

ax.set_xticks(
    np.arange(len(capex_heatmap.columns))
)

ax.set_xticklabels([
    f"{h:g} h"
    for h in capex_heatmap.columns
])

ax.set_yticks(
    np.arange(len(capex_heatmap.index))
)

ax.set_yticklabels(
    capex_heatmap.index
)

for i in range(len(capex_heatmap.index)):

    for j in range(len(capex_heatmap.columns)):

        value = capex_heatmap.iloc[i, j]

        color = (
            "black"
            if image.norm(value) > 0.65
            else "white"
        )

        ax.text(
            j, i,
            f"{value:.1f}",
            ha="center",
            va="center",
            color=color,
            fontweight="bold"
        )

ax.set_xlabel("Storage Duration")

ax.set_ylabel("Battery Power (MW)")

ax.set_title(
    "Illustrative Break-Even Investment Cost\n"
    "15 Years, 7% Discount Rate, No OPEX"
)

fig.colorbar(
    image,
    ax=ax,
    label="Break-even CAPEX (EUR/kWh)"
)

plt.tight_layout()

fig.savefig(
    figures_folder / "14_sizing_break_even_capex.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 14. Figure 3: Annual margin versus battery capacity

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for power in POWER_OPTIONS:

    subset = sizing_results[
        sizing_results["Power_MW"] == power
    ].sort_values("Capacity_MWh")

    ax.plot(

        subset["Capacity_MWh"],

        subset["Annual_Margin_EUR"] / 1000,

        marker="o",

        linewidth=2,

        label=f"{power:g} MW"
    )

ax.set_xlabel("Battery Energy Capacity (MWh)")

ax.set_ylabel("Annual Arbitrage Margin (kEUR/year)")

ax.set_title(
    "Impact of Battery Capacity on Arbitrage Margin"
)

ax.legend(title="Battery Power")

ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    figures_folder / "15_sizing_margin_vs_capacity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 15. Figure 4: Equivalent battery cycles

reference_cases = sizing_results[
    sizing_results["Power_MW"] == REFERENCE_POWER
].sort_values("Duration_h")

fig, ax = plt.subplots(
    figsize=(9, 5)
)

bars = ax.bar(

    reference_cases["Duration_h"].astype(str),

    reference_cases["Equivalent_Full_Cycles"],

    color="steelblue",

    width=0.6
)

ax.bar_label(
    bars,
    fmt="%.1f",
    padding=4
)

ax.set_xlabel("Storage Duration (hours)")

ax.set_ylabel("Equivalent Full Cycles per Year")

ax.set_title(
    f"Battery Utilization at {REFERENCE_POWER:g} MW"
)

ax.grid(axis="y", alpha=0.2)

ax.margins(y=0.15)

plt.tight_layout()

fig.savefig(
    figures_folder / "16_sizing_equivalent_cycles.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 16. Final completion message

print("\n" + "=" * 70)

print("STAGE 4 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("Total scenarios:", len(sizing_results))

print("\nResults folder:")

print(results_folder)

print("\nFigures folder:")

print(figures_folder)

print("\nAll results and figures saved successfully.")
