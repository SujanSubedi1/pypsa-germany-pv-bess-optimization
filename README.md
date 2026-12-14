# Optimal Sizing, Dispatch and Techno-Economic Risk Assessment of PV–Battery Energy Storage Systems in Germany

**Author:** Sujan Subedi

## Project Overview

This project develops a comprehensive energy system optimization and techno-economic assessment framework for standalone battery energy storage systems (BESS) and hybrid solar PV–BESS configurations in the German electricity market.

The framework integrates historical electricity market data, mixed-integer linear programming, renewable energy integration, battery capacity sizing, rolling-horizon optimization and stochastic investment risk assessment.

## Research Objectives

- Optimize battery charging and discharging using historical German day-ahead electricity prices.
- Evaluate the economic performance of different battery power and energy capacities.
- Investigate solar PV integration and renewable energy curtailment.
- Assess investment feasibility through NPV, IRR and discounted cash flow analysis.
- Compare perfect-foresight and forecast-based trading strategies.
- Quantify battery degradation and investment uncertainty through Monte Carlo simulation.

## Project Methodology

| Stage | Description |
|---|---|
| 01 | Standalone battery arbitrage optimization |
| 02 | German electricity market analysis |
| 03 | Annual battery dispatch optimization |
| 04 | Battery capacity sizing |
| 05 | Solar PV and battery integration |
| 06 | Techno-economic assessment |
| 07 | Rolling-horizon optimization and price forecasting |
| 08 | Battery degradation and Monte Carlo risk analysis |

## Technical Scope

- 8,760 hourly electricity market observations for 2025
- Nine battery capacity configurations
- Four standalone and hybrid energy system scenarios
- Three electricity trading strategies
- 30,000 Monte Carlo financial evaluations
- 15-year investment assessment

## Tools and Technologies

Python, PyPSA, Linopy, HiGHS, SciPy, NumPy, Pandas and Matplotlib.

## Data Sources

- SMARD — German electricity market data: https://www.smard.de/
- PVGIS — European Commission Joint Research Centre: https://re.jrc.ec.europa.eu/
- Documented techno-economic and battery degradation assumptions

## Model Limitations

The framework uses historical market prices, hourly temporal resolution and illustrative investment assumptions. Perfect-foresight optimization represents a theoretical operating benchmark rather than achievable future trading performance. Battery degradation and uncertainty are represented using simplified screening models.

## Repository Status

Computational modelling completed. Repository consolidation, results documentation and reproducibility checks are in progress.

## Author

**Sujan Subedi**

Research interests: Energy Systems Modelling, Battery Energy Storage, Electricity Markets, Renewable Energy Integration and Techno-Economic Analysis.
