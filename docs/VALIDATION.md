# Model Validation and Reproducibility

## 1. Overview

The modelling framework incorporates numerical validation, physical consistency checks and financial verification to ensure the reliability and reproducibility of the simulation results.

## 2. Technical Validation

| Validation criterion | Status |
|---|---|
| Python syntax verification | Passed |
| Electricity supply–demand balance | Passed |
| Battery state-of-charge consistency | Passed |
| Charging and discharging constraints | Passed |
| Annual energy balance | Passed |
| Cross-scenario numerical consistency | Passed |
| Discounted cash flow verification | Passed |
| Monte Carlo result reproducibility | Passed |

## 3. Physical Model Validation

The energy system optimization framework incorporates checks for:

- Electricity balance at each simulation timestep.
- Battery charging and discharging power limits.
- Battery energy capacity constraints.
- State-of-charge continuity and conversion losses.
- Prevention of simultaneous charging and discharging.
- Grid connection capacity constraints.
- Consistency between the optimization objective and calculated operating margins.

## 4. Financial and Stochastic Validation

The techno-economic assessment and Monte Carlo simulation were independently re-executed using the original scenario results and documented modelling assumptions.

Seven regenerated financial and statistical result tables matched the original outputs within numerical tolerance.

The verification covered:

- Net present value and discounted cash flows.
- Incremental battery investment economics.
- Battery degradation and replacement costs.
- Monte Carlo investment risk distributions.
- Spearman rank sensitivity coefficients.

A fixed random seed ensures reproducibility of the stochastic analysis.

## 5. Automated Testing

Six automated tests are included in the repository to verify numerical consistency and financial calculations.

To execute the validation tests, run the following command from the repository root:

`python -m unittest discover -s tests -v`

## 6. Computational Environment

The framework was originally developed using Python 3.11 in the Spyder integrated development environment.

The principal computational libraries are:

- PyPSA
- Linopy
- HiGHS
- SciPy
- NumPy
- Pandas
- Matplotlib

Dependency requirements are documented in `requirements.txt`.

## 7. Validation Scope and Limitations

The financial and stochastic modelling stages have been independently reproduced. Full independent reproduction of the historical dispatch optimization requires the original electricity market and solar generation datasets.

The validation procedures establish numerical and methodological consistency within the defined modelling assumptions. They do not constitute validation against measured commercial battery operation.

Historical market conditions, perfect-foresight assumptions, simplified degradation relationships and uncertain investment parameters should be considered when interpreting the results.
