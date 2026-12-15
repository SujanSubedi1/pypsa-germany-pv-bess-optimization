# Packaging validation

- Eight supplied scripts plus runner compile successfully.
- Six unit tests of supplied summary data pass (`python -m unittest discover -s tests -v`).
- Actual Stage 6 and Stage 8 reruns on a separate copy finished successfully. Regenerated tables matched the originals, including their labels, with numeric tolerances rtol=1e-8, atol=1e-7 (matching missing values): financial_summary_2025.csv, annual_cash_flows.csv, incremental_battery_economics.csv, degradation_base_case.csv, battery_lifetime_cashflows.csv, monte_carlo_risk_summary.csv, spearman_sensitivity.csv.
- Original supplied CSV, JSON and PNG files are preserved in this package; reruns did not overwrite them. No raw inputs were supplied and PyPSA/HiGHS were unavailable in this validation environment, so Stages 1–5 and 7 were not independently rerun. A successful summary check does not establish hourly dispatch optimality.
- The Stage 7 independent full-year fallback was disabled to require the upstream benchmark; the optimization formulation and cost assumptions were not changed. Stage 5 now uses the data directory for its cache. All eight scripts now resolve the repository root, and Stage 2 output feeds Stages 3–5 and 7; Stages 6 and 8 consume upstream summaries.
- Noninteractive backend warnings on plt.show() occurred during the finance/risk reruns; output figures were still saved.

Validation environment (not the original author environment): Python 3.13.5
- numpy: 2.3.5
- pandas: 2.2.3
- scipy: 1.17.0
- matplotlib: 3.10.8

Before publication, verify original dependency versions and data terms; select a code license explicitly if desired.
