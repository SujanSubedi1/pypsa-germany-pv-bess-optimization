# Input data and provenance

No original input series are distributed in this package. The included CSV summaries and selected figures are the author's supplied model outputs; review rights before public release.

## SMARD electricity market data

Source: **Bundesnetzagentur | SMARD.de** — [download market data](https://www.smard.de/en/downloadcenter/download-market-data/).

1. Select market / wholesale prices, Germany–Luxembourg bidding zone, hourly resolution, 1 January–31 December 2025, English CSV export.
2. Save the original semicolon-separated file as `data/germany_day_ahead_2025.csv`. Do not resave through Excel. The parser expects `Start date` and a column containing `Germany/Luxembourg`, decimal point, and timestamps such as `Jan 1, 2025 12:00 AM`.
3. Run Stage 2 to generate `results/cleaned_prices_2025.csv`. This has 8,760 consecutive hourly timestamps, naive UTC (first 2024-12-31 23:00, last 2025-12-31 22:00), with `Timestamp_UTC` and `Price_EUR_MWh` columns. DST is localized to Europe/Berlin before UTC conversion.

The [SMARD data-use page](https://www.smard.de/en/datennutzung) states general CC BY 4.0 licensing but also notes an ongoing review specific to wholesale prices (checked 15 December 2026). Do not upload raw or cleaned market prices or hourly dispatch exports containing prices without confirming rights. Review derived tables and figures as well. The hourly dataset aggregates the quarter-hour market after 1 October 2025; see [SMARD's resolution notice](https://www.smard.de/en/15-minute-wholesale-prices-available-218078).

## PVGIS solar profile

Source: [Photovoltaic Geographic Information System (PVGIS), European Commission Joint Research Centre](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en). Data and calculations based on PVGIS – © European Union, Joint Research Centre.

Stage 5 requests 2025 hourly modeled PV output from PVGIS 6 (SARAH-3), location 49.59 N, 11.00 E, south-facing 30° tilt, 1 kWp normalization and system efficiency 0.86. The resulting 1 kWp hourly output (W) is divided by 1000 and bounded to [0,1] before scaling to a 10 MWp farm. Satellite sampling timestamps are floored to their source hour. The actual original response contained eight missing values; internal gaps of up to three hours were interpolated. The audit is in `results/pv_imputed_hours_2025.csv`.

For exact reproduction, put the original cached `pvgis6_raw_2025.json` from Stage 5 in `data/`. Otherwise the script requests a fresh response (requires network access; API availability and revisions may affect results). An optional `data/pv_profile_2025_manual.csv` with `Timestamp_UTC` and `PV_CF` columns is accepted if it matches all UTC timestamps and has verified provenance.

See [PVGIS usage conditions](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/general-information/usage-conditions-data-protection_en). PVGIS allows use with acknowledgement; this project is not endorsed by the European Commission.

## Dependency versions

Original solver/library versions were not in the supplied results. For a reproducible environment, run `python -m pip freeze > environment-lock.txt` in the same environment used to execute the models, and review the file before publication. `requirements.txt` is an initial compatibility specification, not a tested exact lockfile.
