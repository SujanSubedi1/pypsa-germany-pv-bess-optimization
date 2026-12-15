# PV–BESS optimization in the German electricity market

**Optimal sizing, dispatch and techno-economic risk assessment**  
Sujan Subedi | Independent energy modelling portfolio | Historical year: 2025

A reproducible modelling workflow for standalone battery energy storage (BESS) and co-located solar PV, combining PyPSA/Linopy mixed-integer optimization, SciPy/HiGHS rolling-horizon backtesting, discounted cash flow and stochastic investment screening.

## Key findings

The supplied 2025 model outputs yield the following results. All operating margins exclude investment and fixed O&M costs.

| Indicator | Result |
|---|---:|
| Market observations / negative-price hours | 8,760 / 573 |
| Mean day-ahead price | €89.32/MWh |
| 5 MW / 10 MWh reference BESS annual arbitrage margin | €458,642 |
| Reference battery equivalent full cycles | 657.1/year |
| 10 MW / 40 MWh highest NPV among nine sizing cases (Stage 6) | €2.09 million |
| PV + grid-enabled BESS margin vs PV only | +87.05% |
| Solar-only battery charging curtailment reduction vs PV only | 42.77% |
| Persistence-forecast strategy capture of perfect-foresight margin | 83.67% |
| Reference perfect-foresight NPV after ageing/replacement | −€350,916 |
| Forecast-based probability of negative NPV (assumed distributions) | 94.07% |

### Electricity market and capacity sizing

![Monthly-hourly price heatmap](figures/06_price_heatmap.png)

*Source: Bundesnetzagentur | SMARD.de; author's processing of 2025 hourly data.*

![Annual margin across nine battery sizes](figures/13_sizing_annual_margin.png)

*Source: author's model based on Bundesnetzagentur | SMARD.de. Three durations were solved at 5 MW; six cases were scaled exactly under nonbinding grid and proportional capacity assumptions.*

At fixed 5 MW, increasing storage from 10 to 20 MWh raises gross annual margin from €458,642 to €740,264 (+61.4%), not by a factor of two. At constant duration, operating value scales proportionally with power under these specific model assumptions.

### Hybrid system comparison

| Scenario | Annual margin | Curtailed PV | Curtailment rate |
|---|---:|---:|---:|
| 10 MWp PV only | €549,562 | 4,065 MWh | 34.90% |
| 5 MW / 10 MWh BESS only | €458,642 | — | — |
| PV + BESS, solar-only charging | €901,638 | 2,326 MWh | 19.97% |
| PV + BESS, grid-enabled charging | €1,027,961 | 3,508 MWh | 30.12% |

![Hybrid operating margin](figures/17_hybrid_margin_comparison.png)

*Source: author's model based on Bundesnetzagentur | SMARD.de; data and calculations based on PVGIS – © European Union, Joint Research Centre.*

A grid-enabled battery maximizes margin among the four tested scenarios, whereas solar-only charging minimizes curtailment. Curtailment includes economic and grid-constrained curtailment; the model does not separately attribute the causes. All PV-containing scenarios have negative total NPV under the illustrative Stage 6 costs, although incremental storage NPV is positive (+€0.205m solar-only; +€1.233m grid-enabled).

### Investment and information risk

![Sizing NPV](figures/17_sizing_npv_heatmap.png)

*Stage 6: 15 years, 7% discount rate, illustrative costs and proxy margin declines; excludes replacement.*

![Rolling-horizon trading results](figures/17_strategy_annual_margin.png)

| Trading strategy | Annual margin | Benchmark capture | NPV with ageing | Simulated negative-NPV frequency |
|---|---:|---:|---:|---:|
| Perfect foresight | €458,642 | 100% | −€350,916 | 70.10% |
| Daily cleared prices | €447,823 | 97.64% | −€452,605 | 76.12% |
| Persistence forecast | €383,752 | 83.67% | −€986,861 | 94.07% |

![NPV distributions](figures/23_monte_carlo_npv.png)

*Source: author's calculations from SMARD-based operating results and assumed uncertainty distributions; 10,000 paired draws per strategy, seed 42. These are scenario-conditioned frequencies, not calibrated failure probabilities.*

The 5 MW / 10 MWh perfect-foresight reference case shifts from +€0.972m NPV with constant margin and no ageing (Stage 8 counterfactual) to −€0.351m with capacity fade and two replacements. The Stage 6 counterpart is +€0.526m because it uses an annual margin-decline proxy instead. The two financial models should not be conflated. Operating margin and battery CAPEX dominate the forecast-based Spearman analysis (ρ = +0.741 and −0.580).

## Model and methods

- **Dispatch:** signed market generator, electricity bus, optional solar generator and StorageUnit. Maximize hourly export revenue minus purchase cost; enforce bus balance, power/energy limits and SOC dynamics. Equal charge/discharge efficiency = √0.90. Initial and terminal SOC zero for annual runs. Binary operating restrictions and post-solve checks prevent simultaneous charge/discharge. In the hybrid model, additional binary hours are added if overlap occurs.
- **Sizing:** 2.5/5/10 MW × 1/2/4 hours with a fixed 10 MW grid connection; compare discrete configurations rather than claim continuous capacity optimization. Stages 3, 5, 7 and 8 reference a 5 MW connection; Stage 6 prices each according to its configuration.
- **PV:** 10 MWp near Erlangen, PVGIS 6 SARAH-3 model output, 30° south-facing, 0.86 system efficiency, 8 imputed hourly observations (maximum gap 3 hours). A shared AC bus and grid connection limit of 5 MW are used.
- **Trading:** annual perfect foresight; cleared current-day prices plus one forecast day; pre-auction persistence schedule based on the previous published delivery-day prices. Execute only the first day and carry SOC forward. Daylight-saving days are retained. The forecast strategy assumes full acceptance at realized clearing prices; no explicit bid acceptance or imbalance modelling.
- **Finance:** real 15-year cash flows, 7% base discount rate, €800/kWp PV, €150/kW BESS power, €150/kWh BESS energy, €100/kW grid; fixed O&M fractions 1.5%, 2%, 1%. Stage 6 uses PV/battery margin decline of 0.5%/2% per year, no replacements. Stage 8 instead uses annual calendar and throughput-based capacity fade, beginning-of-year SOH-scaled margin/throughput and replacement below 80% SOH at the next year start (65% of initial energy equipment cost). Six independently sampled triangular inputs; 30,000 total evaluations across three strategies.

## Repository structure

```text
scripts/       # eight numbered stages; run independently in Spyder or CLI
data/          # data acquisition instructions; local inputs excluded from Git
results/       # supplied summary outputs and assumption JSONs
figures/       # selected original figures
tests/        # tests of summary-level accounting and source syntax
docs/         # technical report and publication guidance
run_all.py     # sequential workflow runner
requirements.txt
```

## Run the project

Python 3.11 is recommended (the original Spyder environment used 3.11). From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Read [data/README.md](data/README.md) before obtaining the market CSV and PVGIS cache. Save the original hourly CSV in `data/germany_day_ahead_2025.csv`. To regenerate the entire workflow:

```bash
python run_all.py
```

To regenerate just finance and risk from the included summaries (no original time series or PyPSA solve required):

```bash
python run_all.py --stages 6 8
```

The runner executes in numerical order, stops on errors and uses a noninteractive plotting backend. In Spyder, open a numbered script and press F5; paths are relative to the repository root. Full runs overwrite generated files in `results/` and `figures/`; keep a separate copy of the supplied outputs if needed. Stage 7 requires Stage 3 dispatch (automatic full-year fallback disabled for this packaged copy).

## Validation and limitations

The uploaded summaries support the findings above. Summary-level balance and discounted-cash-flow tests are included. Full historical reruns require original data and the solver environment; dependency ranges are not a lockfile. A single historical year is not a forecast, wholesale hourly averages after 1 October 2025 omit quarter-hour arbitrage, and the forecast model does not implement auction clearing. CAPEX/OPEX and degradation inputs are illustrative; taxes, financing, subsidies, additional grid charges, ancillary services, downtime and residual value are excluded. Capacity degradation is a screening approximation rather than reoptimized hourly dispatch. The 10 MW / 40 MWh Stage 6 optimum is not validated as lifetime-optimal with ageing: Stage 8 applies only to the 5 MW / 10 MWh reference battery.

## Sources, rights and documentation

- [Bundesnetzagentur | SMARD.de](https://www.smard.de/en/downloadcenter/download-market-data/) — electricity prices; [data-use conditions](https://www.smard.de/en/datennutzung). Wholesale-price licensing review remains ongoing (checked 15 December 2026). Confirm redistribution rights before public release of raw or derived market data.
- [European Commission Joint Research Centre — PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en) — solar output. Data and calculations based on PVGIS – © European Union, Joint Research Centre.
- [PyPSA documentation](https://docs.pypsa.org/), [SciPy MILP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html).
- [Technical report](docs/technical_report.pdf) | [Data instructions](data/README.md) | [Licensing decision](docs/LICENSING.md).

Code license: not yet selected by the author. Third-party data terms apply independently. Repository packaging and documentation prepared with AI assistance; modelling assumptions and results should be understood and verified by the author before publication.
