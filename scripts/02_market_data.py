
# -*- coding: utf-8 -*-
"""
Project: Optimal Sizing and Techno-Economic
Assessment of PV-Battery Energy Storage Systems

Stage 2: German Electricity Market Analysis

Author: Sujan Subedi
"""

# %% 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# %% 2. Define file location

project_folder = Path(__file__).resolve().parents[1]

file_path = project_folder / "data" / "germany_day_ahead_2025.csv"

results_folder = project_folder / "results"
figures_folder = project_folder / "figures"

results_folder.mkdir(exist_ok=True)
figures_folder.mkdir(exist_ok=True)


# %% 3. Import SMARD electricity market data

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=".",
    encoding="utf-8-sig",
    na_values=["-", ""]
)

df.columns = df.columns.str.strip()

print("Original dataset dimensions:", df.shape)


# %% 4. Extract relevant columns

price_column = next(
    col for col in df.columns
    if "Germany/Luxembourg" in col
)

market_data = df[
    ["Start date", price_column]
].copy()

market_data.columns = [
    "Timestamp",
    "Price_EUR_MWh"
]

market_data["Price_EUR_MWh"] = pd.to_numeric(
    market_data["Price_EUR_MWh"],
    errors="coerce"
)

print("\nEXTRACTED DATA")
print(market_data.head(10))


# %% 5. Convert timestamps

# Example: Jan 1, 2025 12:00 AM

market_data["Timestamp"] = pd.to_datetime(
    market_data["Timestamp"].str.strip(),
    format="%b %d, %Y %I:%M %p",
    errors="raise"
)

market_data = market_data.set_index("Timestamp")


# %% 6. Handle German daylight-saving time

# Preserve original chronological row order.
# Assume SMARD timestamps represent German local time.

market_data.index = market_data.index.tz_localize(
    "Europe/Berlin",
    ambiguous="infer",
    nonexistent="raise"
)

# Convert to UTC for continuous hourly modelling
market_data.index = market_data.index.tz_convert(
    "UTC"
)

market_data = market_data.sort_index()

prices = market_data["Price_EUR_MWh"]


# %% 7. Data validation

expected_index = pd.date_range(
    start="2025-01-01",
    end="2026-01-01",
    freq="h",
    inclusive="left",
    tz="Europe/Berlin"
).tz_convert("UTC")

missing_timestamps = expected_index.difference(
    market_data.index
)

duplicate_timestamps = (
    market_data.index.duplicated().sum()
)

missing_prices = prices.isna().sum()

print("\nDATA VALIDATION")
print("-" * 50)

print("Total observations:", len(prices))
print("Expected observations:", len(expected_index))
print("Missing prices:", missing_prices)
print("Duplicate timestamps:", duplicate_timestamps)
print("Missing timestamps:", len(missing_timestamps))
print("First timestamp:", prices.index.min())
print("Last timestamp:", prices.index.max())

assert missing_prices == 0, "Missing price values"

assert duplicate_timestamps == 0, "Duplicate timestamps"

assert np.isfinite(prices).all(), "Invalid price values"

assert market_data.index.equals(expected_index), (
    "Dataset does not cover every hour of 2025 correctly"
)

print("All data validation tests passed.")


# %% 8. Calculate annual market statistics

negative_hours = (prices < 0).sum()
zero_hours = (prices == 0).sum()
positive_hours = (prices > 0).sum()

statistics = {
    "Total observations": len(prices),
    "Mean price": prices.mean(),
    "Median price": prices.median(),
    "Minimum price": prices.min(),
    "Maximum price": prices.max(),
    "Standard deviation": prices.std(),
    "Negative-price hours": negative_hours,
    "Zero-price hours": zero_hours,
    "Positive-price hours": positive_hours,
    "Negative-price frequency (%)":
        negative_hours / len(prices) * 100
}

print("\nANNUAL MARKET STATISTICS")
print("-" * 50)

for key, value in statistics.items():
    print(f"{key}: {value:.2f}")


# %% 9. Convert to local time for market analysis

# UTC is used for optimization.
# German local time is used for interpreting
# daily and seasonal market behaviour.

local_prices = prices.tz_convert("Europe/Berlin")

# Average hourly price
hourly_average = local_prices.groupby(
    local_prices.index.hour
).mean()

# Monthly average price
monthly_average = local_prices.groupby(
    local_prices.index.month
).mean()

# Daily maximum and minimum prices
daily_maximum = local_prices.resample("D").max()
daily_minimum = local_prices.resample("D").min()

daily_spread = daily_maximum - daily_minimum

print("\nDAILY PRICE SPREAD")
print("-" * 50)

print(
    f"Average daily spread: "
    f"{daily_spread.mean():.2f} EUR/MWh"
)

print(
    f"Maximum daily spread: "
    f"{daily_spread.max():.2f} EUR/MWh"
)


# %% 10. Plot formatting

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# %% 11. Figure 1: Annual electricity prices

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(
    local_prices.index,
    local_prices.values,
    color="steelblue",
    linewidth=0.6
)

ax.axhline(
    0,
    color="firebrick",
    linestyle="--",
    label="Zero price"
)

ax.axhline(
    prices.mean(),
    color="darkgreen",
    linestyle="--",
    label=f"Annual mean: {prices.mean():.2f}"
)

ax.set_ylabel("Electricity price (EUR/MWh)")
ax.set_xlabel("Date")
ax.set_title("German Day-Ahead Electricity Prices - 2025")

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    figures_folder / "01_annual_prices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 12. Figure 2: Average hourly price

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    hourly_average.index,
    hourly_average.values,
    color="steelblue",
    marker="o",
    linewidth=2
)

ax.fill_between(
    hourly_average.index,
    hourly_average.values,
    alpha=0.15,
    color="steelblue"
)

ax.set_xticks(np.arange(0, 24, 2))

ax.set_xlabel("Hour of the day (German local time)")
ax.set_ylabel("Average price (EUR/MWh)")
ax.set_title("Average Intraday Electricity Price Profile")

ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    figures_folder / "02_hourly_price_profile.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 13. Figure 3: Monthly electricity prices

months = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

fig, ax = plt.subplots(figsize=(12, 5))

ax.bar(
    months,
    monthly_average.values,
    color="steelblue"
)

ax.axhline(
    prices.mean(),
    color="firebrick",
    linestyle="--",
    label="Annual mean"
)

ax.set_ylabel("Average price (EUR/MWh)")
ax.set_title("Monthly Average Electricity Prices - 2025")

ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

fig.savefig(
    figures_folder / "03_monthly_prices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 14. Figure 4: Price duration curve

sorted_prices = np.sort(prices.values)[::-1]

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    np.arange(1, len(sorted_prices) + 1),
    sorted_prices,
    color="darkgreen",
    linewidth=2
)

ax.axhline(
    0,
    color="firebrick",
    linestyle="--"
)

ax.set_xlabel("Ranked hours")
ax.set_ylabel("Electricity price (EUR/MWh)")
ax.set_title("Electricity Price Duration Curve - 2025")

ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    figures_folder / "04_price_duration_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 15. Figure 5: Electricity price distribution

fig, ax = plt.subplots(figsize=(11, 5))

ax.hist(
    prices,
    bins=100,
    color="steelblue",
    edgecolor="white"
)

ax.axvline(
    prices.mean(),
    color="firebrick",
    linestyle="--",
    linewidth=2,
    label=f"Mean: {prices.mean():.2f}"
)

ax.axvline(
    0,
    color="black",
    linestyle="--",
    label="Zero price"
)

ax.set_xlabel("Electricity price (EUR/MWh)")
ax.set_ylabel("Number of hours")
ax.set_title("Distribution of Electricity Market Prices")

ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

fig.savefig(
    figures_folder / "05_price_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 16. Figure 6: Monthly-hourly price heatmap

heatmap_data = pd.DataFrame({
    "Price": local_prices.values,
    "Month": local_prices.index.month,
    "Hour": local_prices.index.hour
})

heatmap = heatmap_data.pivot_table(
    values="Price",
    index="Month",
    columns="Hour",
    aggfunc="mean"
)

fig, ax = plt.subplots(figsize=(13, 6))

image = ax.imshow(
    heatmap.values,
    aspect="auto",
    cmap="RdYlGn_r"
)

ax.set_xticks(np.arange(24))
ax.set_yticks(np.arange(12))
ax.set_yticklabels(months)

ax.set_xlabel("Hour of the day (German local time)")
ax.set_ylabel("Month")

ax.set_title(
    "Average Electricity Prices by Month and Hour"
)

colorbar = fig.colorbar(image, ax=ax)

colorbar.set_label("Electricity price (EUR/MWh)")

plt.tight_layout()

fig.savefig(
    figures_folder / "06_price_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# %% 17. Export cleaned data for PyPSA

# PyPSA snapshots will use timezone-naive UTC.
# The timestamps still represent UTC, not local time.

cleaned_data = market_data.copy()

cleaned_data.index = (
    cleaned_data.index.tz_localize(None)
)

cleaned_data.to_csv(
    results_folder / "cleaned_prices_2025.csv",
    index_label="Timestamp_UTC"
)


# %% 18. Export annual statistics

summary = pd.DataFrame(
    list(statistics.items()),
    columns=["Indicator", "Value"]
)

summary.to_csv(
    results_folder / "market_statistics_2025.csv",
    index=False
)

print("\nAll figures and results saved successfully.")
print("\nSTAGE 2 COMPLETED SUCCESSFULLY")
