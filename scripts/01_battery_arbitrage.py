
# -*- coding: utf-8 -*-
"""
Project: Optimal Sizing and Techno-Economic Assessment
         of PV-Battery Energy Storage Systems in Germany

Stage 1: Standalone Battery Arbitrage Optimization

Author: Sujan Subedi
Tools: Python, PyPSA, HiGHS
"""

# %% 1. Import libraries

import pypsa
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# %% 2. Define battery parameters

battery_power = 5.0          # MW
battery_capacity = 10.0      # MWh
round_trip_efficiency = 0.90
grid_capacity = 5.0          # MW

charging_efficiency = np.sqrt(round_trip_efficiency)
discharging_efficiency = np.sqrt(round_trip_efficiency)

storage_duration = battery_capacity / battery_power

dt = 1.0                     # Hours per snapshot

print("\nBATTERY PARAMETERS")
print("-" * 50)

print(f"Battery power: {battery_power:.2f} MW")
print(f"Battery capacity: {battery_capacity:.2f} MWh")
print(f"Storage duration: {storage_duration:.2f} hours")
print(f"Charging efficiency: {charging_efficiency:.2%}")
print(f"Discharging efficiency: {discharging_efficiency:.2%}")
print(f"Round-trip efficiency: {round_trip_efficiency:.2%}")


# %% 3. Define simulation period

snapshots = pd.date_range(
    start="2024-06-01 00:00",
    periods=24,
    freq="h"
)

hours = np.arange(len(snapshots))


# %% 4. Create synthetic electricity prices

# Default electricity price: 60 EUR/MWh

prices = pd.Series(
    60.0,
    index=snapshots,
    name="Price_EUR_MWh"
)

# Low-price period: 10:00 to 13:00
prices.iloc[10:13] = 20.0

# High-price period: 18:00 to 21:00
prices.iloc[18:21] = 120.0

print("\nELECTRICITY MARKET PRICES")
print("-" * 50)
print(prices)


# %% 5. Initialize PyPSA network

n = pypsa.Network()

n.set_snapshots(snapshots)

# Each snapshot represents one hour
n.snapshot_weightings.loc[:, :] = dt

# Define energy carriers
n.add("Carrier", "electricity")
n.add("Carrier", "battery")

# Create electricity bus
n.add(
    "Bus",
    "electricity",
    carrier="electricity"
)


# %% 6. Add external electricity market

# Positive dispatch = electricity purchase
# Negative dispatch = electricity sale

n.add(
    "Generator",
    "market",
    bus="electricity",
    carrier="electricity",
    p_nom=grid_capacity,
    p_min_pu=-1.0,
    p_max_pu=1.0,
    marginal_cost=prices
)


# %% 7. Add battery energy storage system

# Allow optimizer to determine SOC at every hour,
# except the final hour, when SOC must equal zero.

terminal_soc = pd.Series(
    np.nan,
    index=snapshots
)

terminal_soc.iloc[-1] = 0.0

n.add(
    "StorageUnit",
    "battery",
    bus="electricity",
    carrier="battery",

    # Battery power and energy capacity
    p_nom=battery_power,
    max_hours=storage_duration,

    # Charging and discharging limits
    p_min_pu=-1.0,
    p_max_pu=1.0,

    # Battery efficiencies
    efficiency_store=charging_efficiency,
    efficiency_dispatch=discharging_efficiency,

    # Simplified operating assumptions
    standing_loss=0.0,
    marginal_cost=0.0,

    # Initial and terminal conditions
    state_of_charge_initial=0.0,
    state_of_charge_set=terminal_soc,
    cyclic_state_of_charge=False
)


# %% 8. Run optimization

print("\nRUNNING OPTIMIZATION")
print("-" * 50)

status, condition = n.optimize(
    solver_name="highs"
)

print(f"Optimization status: {status}")
print(f"Termination condition: {condition}")

if status != "ok" or condition != "optimal":
    raise RuntimeError(
        f"Optimization failed: {status}, {condition}"
    )


# %% 9. Extract optimized results

# Charging power in MW
charging = n.storage_units_t.p_store["battery"]

# Discharging power in MW
discharging = n.storage_units_t.p_dispatch["battery"]

# State of charge in MWh
soc = n.storage_units_t.state_of_charge["battery"]

# Net electricity exchange with market in MW
market_power = n.generators_t.p["market"]

# Net battery power
net_battery_power = discharging - charging

# Positive market power represents imports
market_import = market_power.clip(lower=0)

# Negative market power represents exports
market_export = (-market_power).clip(lower=0)

# Combine results into a DataFrame
results = pd.DataFrame({
    "Price_EUR_MWh": prices,
    "Charging_MW": charging,
    "Discharging_MW": discharging,
    "Net_Battery_Power_MW": net_battery_power,
    "SOC_MWh": soc,
    "SOC_Percent": soc / battery_capacity * 100,
    "Market_Power_MW": market_power,
    "Market_Import_MW": market_import,
    "Market_Export_MW": market_export
})

print("\nHOURLY OPTIMIZATION RESULTS")
print("-" * 50)
print(results.round(3).to_string())


# %% 10. Calculate energy performance

energy_purchased = (market_import * dt).sum()

energy_sold = (market_export * dt).sum()

energy_charged = (charging * dt).sum()

energy_discharged = (discharging * dt).sum()

energy_losses = energy_charged - energy_discharged

if energy_charged > 0:
    actual_efficiency = (
        energy_discharged / energy_charged
    )
else:
    actual_efficiency = np.nan

# Equivalent full discharge cycles
# Based on internally withdrawn battery energy
equivalent_cycles = (
    energy_discharged /
    discharging_efficiency /
    battery_capacity
)

print("\nENERGY PERFORMANCE")
print("-" * 50)

print(f"Energy purchased: {energy_purchased:.2f} MWh")
print(f"Energy sold: {energy_sold:.2f} MWh")
print(f"Energy losses: {energy_losses:.2f} MWh")
print(f"Maximum SOC: {soc.max():.2f} MWh")
print(f"Minimum SOC: {soc.min():.2f} MWh")
print(f"Final SOC: {soc.iloc[-1]:.2f} MWh")
print(f"Actual efficiency: {actual_efficiency:.2%}")
print(f"Equivalent full cycles: {equivalent_cycles:.2f}")


# %% 11. Economic analysis

purchase_cost = (
    market_import * prices * dt
).sum()

sales_revenue = (
    market_export * prices * dt
).sum()

arbitrage_margin = sales_revenue - purchase_cost

# Weighted average purchase price
if energy_purchased > 0:
    average_purchase_price = (
        purchase_cost / energy_purchased
    )
else:
    average_purchase_price = np.nan

# Weighted average selling price
if energy_sold > 0:
    average_selling_price = (
        sales_revenue / energy_sold
    )
else:
    average_selling_price = np.nan

# Hourly economic performance
results["Purchase_Cost_EUR"] = (
    market_import * prices * dt
)

results["Sales_Revenue_EUR"] = (
    market_export * prices * dt
)

results["Net_Margin_EUR"] = (
    results["Sales_Revenue_EUR"]
    - results["Purchase_Cost_EUR"]
)

results["Cumulative_Margin_EUR"] = (
    results["Net_Margin_EUR"].cumsum()
)

print("\nECONOMIC PERFORMANCE")
print("-" * 50)

print(f"Electricity purchase cost: EUR {purchase_cost:.2f}")
print(f"Electricity sales revenue: EUR {sales_revenue:.2f}")
print(f"Daily arbitrage margin: EUR {arbitrage_margin:.2f}")
print(f"Average purchase price: EUR {average_purchase_price:.2f}/MWh")
print(f"Average selling price: EUR {average_selling_price:.2f}/MWh")
print(f"PyPSA objective value: EUR {n.objective:.2f}")


# %% 12. Model validation

tolerance = 1e-5

# Test 1: Electricity bus power balance
assert np.allclose(
    market_power + discharging - charging,
    0,
    atol=tolerance
), "Electricity balance failed"

# Test 2: Charging power limits
assert (charging >= -tolerance).all()
assert (
    charging <= battery_power + tolerance
).all(), "Charging power limit violated"

# Test 3: Discharging power limits
assert (discharging >= -tolerance).all()
assert (
    discharging <= battery_power + tolerance
).all(), "Discharging power limit violated"

# Test 4: Grid connection power limits
assert (
    market_power.abs() <= grid_capacity + tolerance
).all(), "Grid capacity exceeded"

# Test 5: Battery energy capacity
assert (
    soc >= -tolerance
).all(), "Negative state of charge"

assert (
    soc <= battery_capacity + tolerance
).all(), "Battery energy capacity exceeded"

# Test 6: Battery state-of-charge equation
previous_soc = soc.shift(
    1,
    fill_value=0.0
)

expected_soc = (
    previous_soc
    + charging_efficiency * charging * dt
    - discharging * dt / discharging_efficiency
)

assert np.allclose(
    soc,
    expected_soc,
    atol=tolerance
), "Battery energy balance failed"

# Test 7: Terminal state of charge
assert np.isclose(
    soc.iloc[-1],
    0,
    atol=tolerance
), "Final SOC is not zero"

# Test 8: Simultaneous charging and discharging
assert not (
    (charging > tolerance)
    & (discharging > tolerance)
).any(), "Simultaneous charging and discharging detected"

# Test 9: Economic objective consistency
assert np.isclose(
    arbitrage_margin,
    -n.objective,
    atol=tolerance
), "Economic objective mismatch"

print("\nMODEL VALIDATION")
print("-" * 50)
print("All validation tests passed successfully.")


# %% 13. Create output folders

project_folder = Path(__file__).resolve().parents[1]

results_folder = project_folder / "results"
figures_folder = project_folder / "figures"

results_folder.mkdir(exist_ok=True)
figures_folder.mkdir(exist_ok=True)


# %% 14. Configure plotting style

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# %% 15. Plot battery optimization results

# Use numerical hours consistently in all subplots.
# This fixes the empty dispatch graph.

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 10),
    sharex=True
)

# ------------------------------------------
# Plot 1: Electricity market prices
# ------------------------------------------

# Extend prices to show the full final hour
price_hours = np.arange(len(snapshots) + 1)

price_values = np.append(
    prices.values,
    prices.iloc[-1]
)

axes[0].step(
    price_hours,
    price_values,
    where="post",
    color="steelblue",
    linewidth=2
)

axes[0].set_ylabel("Price (EUR/MWh)")
axes[0].set_title("(a) Electricity Market Prices")

axes[0].set_ylim(0, 140)

# Highlight cheap and expensive periods
axes[0].axvspan(
    10, 13,
    color="royalblue",
    alpha=0.08
)

axes[0].axvspan(
    18, 21,
    color="seagreen",
    alpha=0.08
)


# ------------------------------------------
# Plot 2: Charging and discharging
# ------------------------------------------

# Negative power represents charging
axes[1].bar(
    hours + 0.5,
    -charging.values,
    width=0.8,
    color="royalblue",
    label="Charging"
)

# Positive power represents discharging
axes[1].bar(
    hours + 0.5,
    discharging.values,
    width=0.8,
    color="seagreen",
    label="Discharging"
)

axes[1].axhline(
    0,
    color="black",
    linewidth=0.8
)

axes[1].set_ylabel("Power (MW)")
axes[1].set_title("(b) Optimal Battery Dispatch")

axes[1].set_ylim(
    -battery_power * 1.2,
    battery_power * 1.2
)

axes[1].legend(loc="upper left")


# ------------------------------------------
# Plot 3: Battery state of charge
# ------------------------------------------

# SOC is measured at the end of each snapshot.
# Include the initial SOC at hour zero.

soc_hours = np.arange(len(snapshots) + 1)

soc_values = np.append(
    0.0,
    soc.values
)

axes[2].plot(
    soc_hours,
    soc_values,
    color="darkgreen",
    marker="o",
    markersize=4,
    linewidth=2
)

axes[2].fill_between(
    soc_hours,
    soc_values,
    color="seagreen",
    alpha=0.15
)

axes[2].axhline(
    battery_capacity,
    color="gray",
    linestyle="--",
    linewidth=1,
    label="Maximum capacity"
)

axes[2].set_ylabel("Stored Energy (MWh)")
axes[2].set_title("(c) Battery State of Charge")
axes[2].set_xlabel("Hour of the Day")

axes[2].set_ylim(
    0,
    battery_capacity * 1.15
)

axes[2].set_xticks(
    np.arange(0, 25, 2)
)

axes[2].legend(loc="upper left")


# General plot formatting

for ax in axes:
    ax.grid(alpha=0.2)
    ax.set_xlim(0, 24)
    ax.set_axisbelow(True)

fig.suptitle(
    "Optimal Battery Energy Storage Operation\n"
    f"{battery_power:g} MW / {battery_capacity:g} MWh",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

fig.savefig(
    figures_folder / "battery_dispatch.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 16. Plot cumulative economic performance

fig, ax = plt.subplots(
    figsize=(11, 5)
)

cumulative_margin = np.append(
    0.0,
    results["Cumulative_Margin_EUR"].values
)

ax.step(
    np.arange(len(snapshots) + 1),
    cumulative_margin,
    where="post",
    color="darkgreen",
    linewidth=2
)

ax.fill_between(
    np.arange(len(snapshots) + 1),
    cumulative_margin,
    0,
    step="post",
    where=cumulative_margin >= 0,
    color="seagreen",
    alpha=0.15
)

ax.fill_between(
    np.arange(len(snapshots) + 1),
    cumulative_margin,
    0,
    step="post",
    where=cumulative_margin < 0,
    color="firebrick",
    alpha=0.15
)

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlabel("Hour of the Day")
ax.set_ylabel("Cumulative Margin (EUR)")
ax.set_title("Cumulative Battery Arbitrage Margin")

ax.set_xlim(0, 24)
ax.set_xticks(np.arange(0, 25, 2))

ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    figures_folder / "cumulative_margin.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 17. Export detailed results

results.to_csv(
    results_folder / "battery_dispatch_results.csv",
    index_label="Timestamp"
)


# %% 18. Export summary performance indicators

summary = pd.DataFrame({
    "Parameter": [
        "Battery power",
        "Battery energy capacity",
        "Storage duration",
        "Round-trip efficiency",
        "Energy purchased",
        "Energy sold",
        "Energy losses",
        "Equivalent full cycles",
        "Purchase cost",
        "Sales revenue",
        "Daily arbitrage margin"
    ],

    "Value": [
        battery_power,
        battery_capacity,
        storage_duration,
        round_trip_efficiency * 100,
        energy_purchased,
        energy_sold,
        energy_losses,
        equivalent_cycles,
        purchase_cost,
        sales_revenue,
        arbitrage_margin
    ],

    "Unit": [
        "MW",
        "MWh",
        "hours",
        "%",
        "MWh",
        "MWh",
        "MWh",
        "cycles",
        "EUR",
        "EUR",
        "EUR"
    ]
})

summary.to_csv(
    results_folder / "performance_summary.csv",
    index=False
)

print("\nPERFORMANCE SUMMARY")
print("-" * 50)
print(summary.round(3).to_string(index=False))

print("\nAll results and figures saved successfully.")
print(f"Project location: {project_folder}")
print("\nSTAGE 1 COMPLETED SUCCESSFULLY")
