# -*- coding: utf-8 -*-
"""Stage 5: PV + BESS integration, Germany 2025.
Author: Sujan Subedi
Run the entire file (F5) in Spyder. No main() call is needed.
PVGIS 6 beta: hourly modelled PV output, not measured plant production.
Short internal data gaps are interpolated and documented in an audit CSV.
"""

# %% 1. Imports and model assumptions
print("STAGE 5: script launched", flush=True)
print("Executing the complete PV–BESS integration script.", flush=True)
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pypsa

PV_MWP = 10.0
BATTERY_MW = 5.0
BATTERY_MWH = 10.0
GRID_MW = 5.0
ETA = np.sqrt(0.90)
DT = 1.0
MIP_GAP = 0.0001
TOL = 1e-5
LAT, LON = 49.59, 11.00  # illustrative Erlangen site
TILT, AZIMUTH = 30, 180  # PVGIS 6: south = 180 degrees
PV_SYSTEM_EFFICIENCY = 0.86
API = 'https://photovoltaic-geographic-information-system.ec.europa.eu/api/v6/power/broadband'

# %% 2. Read and validate prices

def load_prices(path):
    df = pd.read_csv(path, parse_dates=['Timestamp_UTC'],
                     index_col='Timestamp_UTC')
    p = df['Price_EUR_MWh'].astype(float)
    p.index = p.index.rename('snapshot')
    expected = pd.date_range('2024-12-31 23:00', periods=8760,
                             freq='h', name='snapshot')
    if not p.index.equals(expected) or not np.isfinite(p).all():
        raise ValueError('Expected 8760 consecutive hourly UTC prices for German local year 2025.')
    return p

# %% 3. Obtain PVGIS 6 solar profile

def parse_pvgis(payload, index):
    # PVGIS 6 returns one hourly slot per requested hour. Missing
    # samples are represented by null and excluded from statistics.count.
    raw = payload.get('power', payload.get('photovoltaic_power'))
    if isinstance(raw, dict):
        raw = raw.get('value', raw.get('values'))
    if raw is None:
        raise ValueError(f'No PV power array in PVGIS response: {list(payload)}')
    values = np.asarray(raw, dtype=float)
    if values.shape != (len(index),):
        raise ValueError(f'Expected {len(index)} hourly slots; got {values.shape}.')
    if np.isinf(values).any():
        raise ValueError('PVGIS response contains infinite values.')

    # Check source hour boundaries before filling any gaps.
    stats = payload.get('statistics', {})
    for key, expected in [('start', index[0]), ('end', index[-1])]:
        if key not in stats:
            raise ValueError('PVGIS response lacks time-boundary statistics.')
        actual = pd.to_datetime(stats[key], utc=True).tz_convert(None).floor('h')
        if actual != expected:
            raise ValueError(f'PVGIS {key} {actual} does not match {expected}.')

    power = pd.Series(values, index=index, name='PV_power_W_per_kWp')
    missing = power.isna()
    count = int(missing.sum())
    if 'count' in stats and int(stats['count']) != int(power.notna().sum()):
        raise ValueError('PVGIS statistics count does not match valid samples.')
    valid = power.dropna()
    if valid.empty or valid.min() < -0.01 or valid.max() > 2000:
        raise ValueError('Unexpected PV power values: expected watts per 1 kWp.')

    # Only repair small internal gaps: at most 1% missing overall and
    # at most 3 consecutive hours. Never extrapolate at the boundaries.
    runs = missing.groupby((missing != missing.shift()).cumsum()).sum()
    longest_gap = int(runs.max()) if len(runs) else 0
    if count / len(power) > 0.01 or longest_gap > 3 or missing.iloc[0] or missing.iloc[-1]:
        raise ValueError('PVGIS gaps exceed the short-gap interpolation policy.')
    filled = power.interpolate(method='time', limit_area='inside')
    if not np.isfinite(filled).all():
        raise ValueError('PVGIS interpolation left invalid values.')
    cf = (filled / 1000).clip(0, 1).rename('PV_CF')
    audit = pd.DataFrame({
        'Original_power_W_per_kWp': power,
        'Final_power_W_per_kWp': filled,
        'PV_CF': cf,
        'Imputed': missing
    }).loc[missing].copy()
    cf.attrs['imputation_audit'] = [
        {'Timestamp_UTC': str(t), 'Estimated_power_W_per_kWp': float(row.Final_power_W_per_kWp),
         'PV_CF': float(row.PV_CF)} for t, row in audit.iterrows()
    ]
    cf.attrs['missing_count'] = count
    cf.attrs['longest_gap_hours'] = longest_gap
    print(f'PVGIS slots: {len(power)}; valid: {len(valid)}; missing: {count}; '
          f'longest gap: {longest_gap} h.', flush=True)
    if count:
        print('Estimated PV power for missing hours (linear time interpolation):', flush=True)
        print(audit[['Final_power_W_per_kWp', 'PV_CF']].to_string(), flush=True)
    return cf


def get_solar_profile(folder, index):
    params = {
        'latitude': LAT, 'longitude': LON,
        'start_time': index[0].strftime('%Y-%m-%dT%H:%M:%S'),
        'end_time': (index[-1] + pd.Timedelta(minutes=59, seconds=59)).strftime('%Y-%m-%dT%H:%M:%S'),
        'frequency': 'Hourly', 'timezone': 'UTC',
        'irradiance_source': 'SARAH-3',
        'surface_tilt': TILT, 'surface_orientation': AZIMUTH,
        'photovoltaic_module': 'cSi:Free standing 2025',
        'photovoltaic_module_type': 'Mono-Facial',
        'system_efficiency': PV_SYSTEM_EFFICIENCY,
        'peak-power': 1, 'verbose': 0,
        'statistics': 'true', 'metadata': 'true'
    }
    # An optional manually prepared file must contain timestamped
    # normalized PV data for the exact same weather period/site.
    manual = folder / 'pv_profile_2025_manual.csv'
    if manual.exists():
        cf = pd.read_csv(manual, parse_dates=['Timestamp_UTC'],
                         index_col='Timestamp_UTC')['PV_CF'].astype(float)
        cf.index = cf.index.rename('snapshot')
        source = 'User-supplied PV profile (verify site, units and provenance)'
    else:
        cache = folder / 'pvgis6_raw_2025.json'
        if cache.exists():
            record = json.loads(cache.read_text(encoding='utf-8'))
            if record.get('params') != params:
                raise ValueError('PVGIS cache parameters differ. Rename/remove pvgis6_raw_2025.json and rerun.')
            print('Reading cached PVGIS response.', flush=True)
        else:
            print('Requesting PVGIS 6 hourly solar data...', flush=True)
            url = API + '?' + urlencode(params)
            try:
                with urlopen(url, timeout=180) as response:
                    payload = json.load(response)
            except Exception as exc:
                raise RuntimeError('PVGIS request failed. Check internet/API availability. '
                                   'Alternatively provide pv_profile_2025_manual.csv with '
                                   'Timestamp_UTC and PV_CF columns.') from exc
            record = {'url': url, 'params': params, 'payload': payload}
            cache.write_text(json.dumps(record, indent=2), encoding='utf-8')
        cf = parse_pvgis(record['payload'], index)
        source = ('PVGIS 6 SARAH-3 / 2025 weather, Erlangen; '
                  f"{cf.attrs['missing_count']} hourly gaps linearly interpolated")
    if not cf.index.equals(index) or not np.isfinite(cf).all():
        raise ValueError('PV profile must match all price timestamps exactly.')
    if (cf < 0).any() or (cf > 1).any() or cf.sum() <= 0:
        raise ValueError('PV_CF must be in [0,1] and have nonzero annual generation.')
    return cf, source

# %% 4. PyPSA network and MILP constraints

def solve_case(prices, cf, pv_mw, battery_mw, battery_mwh, allow_import):
    n = pypsa.Network()
    n.set_snapshots(prices.index)
    n.snapshot_weightings.loc[:, :] = DT
    for carrier in ['electricity', 'solar', 'battery']:
        n.add('Carrier', carrier)
    n.add('Bus', 'electricity', carrier='electricity')
    # Signed market generator: positive import, negative export.
    n.add('Generator', 'market', bus='electricity', carrier='electricity',
          p_nom=GRID_MW, p_min_pu=-1, p_max_pu=1 if allow_import else 0,
          marginal_cost=prices)
    if pv_mw > 0:
        n.add('Generator', 'solar', bus='electricity', carrier='solar',
              p_nom=pv_mw, p_min_pu=0, p_max_pu=cf, marginal_cost=0)
    if battery_mw > 0:
        terminal = pd.Series(np.nan, index=prices.index)
        terminal.iloc[-1] = 0.0
        n.add('StorageUnit', 'battery', bus='electricity', carrier='battery',
              p_nom=battery_mw, max_hours=battery_mwh/battery_mw,
              p_min_pu=-1, p_max_pu=1, efficiency_store=ETA,
              efficiency_dispatch=ETA, standing_loss=0, marginal_cost=0,
              state_of_charge_initial=0, state_of_charge_set=terminal,
              cyclic_state_of_charge=False)

    # Start with binaries in non-positive price hours. For a hybrid,
    # positive-price degeneracy can also occur under a binding grid limit.
    # Detect any overlap and re-solve with binaries at those hours.
    # If needed, enforce binary mode across every hour on the last pass.
    risky = prices.index[prices <= 0].rename('snapshot')

    def no_simultaneous(network, sns):
        if len(risky) == 0:
            return
        m = network.model
        c = m.variables['StorageUnit-p_store']
        d = m.variables['StorageUnit-p_dispatch']
        cdim = next(k for k in c.dims if k != 'snapshot')
        ddim = next(k for k in d.dims if k != 'snapshot')
        c = c.sel({cdim: 'battery', 'snapshot': risky})
        d = d.sel({ddim: 'battery', 'snapshot': risky})
        u = m.add_variables(binary=True, coords=[risky], name='battery_mode')
        m.add_constraints(c <= battery_mw*u, name='charge_mode')
        m.add_constraints(d <= battery_mw*(1-u), name='discharge_mode')

    for attempt in range(5):
        kwargs = {'solver_name': 'highs'}
        if battery_mw > 0:
            kwargs.update(extra_functionality=no_simultaneous,
                          solver_options={'mip_rel_gap': MIP_GAP})
        status, condition = n.optimize(**kwargs)
        if status != 'ok' or condition != 'optimal':
            raise RuntimeError(f'Optimization failed: {status}, {condition}')
        zero = pd.Series(0.0, index=prices.index)
        if battery_mw == 0:
            charge = discharge = soc = zero.copy()
            break
        charge = n.storage_units_t.p_store['battery']
        discharge = n.storage_units_t.p_dispatch['battery']
        soc = n.storage_units_t.state_of_charge['battery']
        overlap = prices.index[(charge > TOL) & (discharge > TOL)]
        if not len(overlap):
            break
        if attempt == 4:
            raise RuntimeError('Simultaneous battery operation remains after all-hour constraints.')
        risky = (prices.index if attempt >= 3 else risky.union(overlap)).rename('snapshot')
        print(f'Re-solving with {len(risky)} binary operating hours.', flush=True)

    pv = n.generators_t.p['solar'] if pv_mw else zero.copy()
    market = n.generators_t.p['market']
    available = cf * pv_mw
    imp, exp = market.clip(lower=0), (-market).clip(lower=0)
    out = pd.DataFrame({'Price_EUR_MWh': prices, 'PV_Available_MW': available,
                        'PV_Generation_MW': pv, 'Charging_MW': charge,
                        'Discharging_MW': discharge, 'SOC_MWh': soc,
                        'Import_MW': imp, 'Export_MW': exp})
    out['Curtailment_MW'] = (available-pv).clip(lower=0)
    out['Purchase_Cost_EUR'] = imp*prices*DT
    out['Sales_Revenue_EUR'] = exp*prices*DT
    out['Net_Margin_EUR'] = out.Sales_Revenue_EUR-out.Purchase_Cost_EUR

    # Validate all hours and annual energy/economic accounting.
    assert np.allclose(pv+market+discharge-charge, 0, atol=TOL, rtol=0)
    assert (market.abs() <= GRID_MW+TOL).all()
    assert (pv >= -TOL).all() and (pv <= available+TOL).all()
    assert (charge >= -TOL).all() and (charge <= battery_mw+TOL).all()
    assert (discharge >= -TOL).all() and (discharge <= battery_mw+TOL).all()
    assert (soc >= -TOL).all() and (soc <= battery_mwh+TOL).all()
    assert np.allclose(soc, soc.shift(1, fill_value=0)+ETA*charge*DT-discharge*DT/ETA,
                       atol=TOL, rtol=0)
    assert abs(soc.iloc[-1]) <= TOL
    assert not ((charge > TOL) & (discharge > TOL)).any()
    if not allow_import:
        assert (imp <= TOL).all()
        assert (charge <= pv+TOL).all()
    assert np.isclose(out.Net_Margin_EUR.sum(), -n.objective, atol=0.01, rtol=1e-8)
    assert np.isclose((pv+imp-exp-charge+discharge).sum()*DT, 0, atol=0.01, rtol=0)
    print('Model validation passed.', flush=True)
    return out

# %% 5. Calculate scenario performance

def summarize(name, out, pv_mw, battery_mw, battery_mwh, allow_import):
    total = lambda col: float(out[col].sum()*DT)
    available, pv = total('PV_Available_MW'), total('PV_Generation_MW')
    charge, discharge = total('Charging_MW'), total('Discharging_MW')
    imports, exports = total('Import_MW'), total('Export_MW')
    sales, costs = out.Sales_Revenue_EUR.sum(), out.Purchase_Cost_EUR.sum()
    margin = sales-costs
    return {'Scenario': name, 'PV_MWp': pv_mw, 'Battery_MW': battery_mw,
            'Battery_MWh': battery_mwh, 'Grid_MW': GRID_MW, 'Grid_charging': allow_import,
            'PV_available_MWh': available, 'PV_generated_MWh': pv,
            'PV_curtailed_MWh': total('Curtailment_MW'),
            'Curtailment_pct': 100*total('Curtailment_MW')/available if available else np.nan,
            'Import_MWh': imports, 'Export_MWh': exports,
            'Battery_charge_MWh': charge, 'Battery_discharge_MWh': discharge,
            'Battery_losses_MWh': charge-discharge,
            'Equivalent_cycles': discharge/(ETA*battery_mwh) if battery_mwh else 0,
            'Purchase_Cost_EUR': costs, 'Sales_Revenue_EUR': sales,
            'Annual_Margin_EUR': margin,
            'Export_capture_price_EUR_MWh': sales/exports if exports else np.nan,
            'Average_import_price_EUR_MWh': costs/imports if imports else np.nan,
            'Negative_price_import_payments_EUR': -out.loc[out.Price_EUR_MWh < 0, 'Purchase_Cost_EUR'].sum()}

# %% 6. Figures

def plot_results(summary, cases, folder):
    labels = ['PV only', 'BESS only', 'PV+BESS\nsolar charging', 'PV+BESS\ngrid charging']
    colors = ['#d4a243', '#4169a1', '#448b72', '#1d6452']
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder/name, dpi=300, bbox_inches='tight')
        plt.show()
    fig, ax = plt.subplots(figsize=(10,5))
    bars = ax.bar(labels, summary.Annual_Margin_EUR/1000, color=colors)
    ax.bar_label(bars, fmt='%.1f', padding=3)
    ax.set(ylabel='Annual net trading margin (kEUR)', title='Annual operating margin by scenario – 2025')
    ax.margins(y=0.15); ax.grid(axis='y', alpha=.2)
    save(fig, '17_hybrid_margin_comparison.png')
    fig, ax = plt.subplots(figsize=(10,5))
    idx = [0,2,3]
    use = summary.iloc[idx].PV_generated_MWh.values
    cut = summary.iloc[idx].PV_curtailed_MWh.values
    ax.bar([labels[i] for i in idx], use, label='PV generated', color='#d4a243')
    ax.bar([labels[i] for i in idx], cut, bottom=use, label='PV curtailed', color='#999999')
    ax.set(ylabel='Solar energy (MWh)', title='PV utilization and curtailment')
    ax.legend(); ax.grid(axis='y', alpha=.2)
    save(fig, '18_hybrid_curtailment.png')
    fig, ax = plt.subplots(figsize=(12,5))
    for (name, out), label, color in zip(cases.items(), labels, colors):
        local = out.index.tz_localize('UTC').tz_convert('Europe/Berlin')
        ax.plot(local+pd.Timedelta(hours=DT), out.Net_Margin_EUR.cumsum()/1000,
                label=label.replace('\n',' '), color=color)
    ax.set(ylabel='Cumulative net margin (kEUR)', title='Cumulative trading margin – 2025')
    ax.legend(); ax.grid(alpha=.2)
    save(fig, '19_hybrid_cumulative_margin.png')
    out = cases['D_PV_BESS_grid']
    local = out.copy(); local.index = local.index.tz_localize('UTC').tz_convert('Europe/Berlin')
    week = local.loc['2025-06-01':'2025-06-07']
    if not week.empty:
        x = week.index.tz_convert('UTC')
        edges = x.append(pd.DatetimeIndex([x[-1]+pd.Timedelta(hours=DT)]))
        prev = out.SOC_MWh.get(x[0].tz_localize(None)-pd.Timedelta(hours=DT), 0)
        fig, ax = plt.subplots(4,1, figsize=(14,11), sharex=True)
        ax[0].step(edges, np.r_[week.Price_EUR_MWh.values, week.Price_EUR_MWh.iloc[-1]], where='post')
        ax[0].axhline(0, color='gray', lw=.8); ax[0].set_ylabel('EUR/MWh')
        ax[1].plot(x, week.PV_Available_MW, label='Available PV', color='#d4a243')
        ax[1].plot(x, week.PV_Generation_MW, label='Actual PV', color='#b47720', ls='--')
        ax[1].plot(x, week.Export_MW, label='Grid export', color='#4169a1')
        ax[1].set_ylabel('MW'); ax[1].legend(ncol=3)
        centers = x+pd.Timedelta(hours=DT/2)
        ax[2].bar(centers, -week.Charging_MW.values, width=.8*DT/24, label='Charge', color='#4169a1')
        ax[2].bar(centers, week.Discharging_MW.values, width=.8*DT/24, label='Discharge', color='#448b72')
        ax[2].set_ylabel('Battery MW'); ax[2].legend(ncol=2)
        ax[3].plot(edges, np.r_[prev, week.SOC_MWh.values], color='#1d6452')
        ax[3].set(ylabel='SOC (MWh)', xlabel='German local time')
        ax[3].xaxis.set_major_formatter(mdates.DateFormatter('%d %b', tz=week.index.tz))
        for a in ax:
            a.grid(alpha=.2); a.set_xlim(edges[0], edges[-1])
        fig.suptitle('Hybrid dispatch: PV, battery and shared grid – June 2025')
        save(fig, '20_hybrid_weekly_dispatch.png')

# %% 7. EXECUTE – runs directly in Spyder (F5)
print('\nSTAGE 5 STARTED', flush=True)
project = Path(__file__).resolve().parents[1]
results_folder = project/'results'; figures_folder = project/'figures'
results_folder.mkdir(exist_ok=True); figures_folder.mkdir(exist_ok=True)
price_file = results_folder/'cleaned_prices_2025.csv'
if not price_file.exists():
    raise FileNotFoundError('Run Stage 2 to generate results/cleaned_prices_2025.csv.')
prices = load_prices(price_file)
print(f'Loaded {len(prices)} hours; mean price {prices.mean():.2f} EUR/MWh')
solar_cf, solar_source = get_solar_profile(project/'data', prices.index)
print(f'Solar source: {solar_source}')
print(f'Potential PV energy: {(PV_MWP*solar_cf).sum()*DT:,.2f} MWh')
solar_cf.to_csv(results_folder/'pv_profile_2025.csv', index_label='Timestamp_UTC')
# Preserve raw response unchanged; record exactly which estimates were used.
imputed_count = solar_cf.attrs.get('missing_count', None)
if imputed_count is not None:
    audit = pd.DataFrame(solar_cf.attrs['imputation_audit'], columns=[
        'Timestamp_UTC', 'Estimated_power_W_per_kWp', 'PV_CF'])
    audit['Method'] = 'Linear time interpolation of internal hourly gap'
    audit['Estimated_PV_MWh'] = audit['PV_CF'] * PV_MWP * DT
    audit.to_csv(results_folder/'pv_imputed_hours_2025.csv', index=False)
    print(f'Imputed PV energy: {audit.Estimated_PV_MWh.sum():.3f} MWh '
          f'({imputed_count} hours).', flush=True)
# Metadata is saved below; remove attrs before combining pandas objects.
longest_pv_gap = solar_cf.attrs.get('longest_gap_hours', None)
solar_cf.attrs.clear()

settings = {'PV_MWp': PV_MWP, 'battery_MW': BATTERY_MW, 'battery_MWh': BATTERY_MWH,
            'grid_MW': GRID_MW, 'round_trip_efficiency': ETA**2, 'solar_source': solar_source,
            'pv_imputed_hours': imputed_count, 'pv_longest_gap_hours': longest_pv_gap,
            'pv_gap_fill_method': 'linear time interpolation' if imputed_count is not None else 'external profile; unknown',
            'latitude': LAT, 'longitude': LON, 'tilt': TILT, 'azimuth': AZIMUTH,
            'PV_system_efficiency': PV_SYSTEM_EFFICIENCY, 'price_file': str(price_file.name),
            'pypsa_version': pypsa.__version__, 'perfect_foresight': True, 'mip_gap': MIP_GAP}
(results_folder/'hybrid_assumptions.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')

scenarios = [
    ('A_PV_only', PV_MWP, 0, 0, False),
    ('B_BESS_only', 0, BATTERY_MW, BATTERY_MWH, True),
    ('C_PV_BESS_solar', PV_MWP, BATTERY_MW, BATTERY_MWH, False),
    ('D_PV_BESS_grid', PV_MWP, BATTERY_MW, BATTERY_MWH, True)
]
cases, rows = {}, []
for name, pv, power, energy, grid_charge in scenarios:
    print('\nOptimizing', name, flush=True)
    out = solve_case(prices, solar_cf, pv, power, energy, grid_charge)
    cases[name] = out
    out.to_csv(results_folder/f'{name}_dispatch_2025.csv', index_label='Timestamp_UTC')
    row = summarize(name, out, pv, power, energy, grid_charge)
    rows.append(row)
    pd.DataFrame(rows).to_csv(results_folder/'hybrid_scenario_comparison_2025.csv', index=False)
    print(f"Annual net margin: EUR {row['Annual_Margin_EUR']:,.2f}")

summary = pd.DataFrame(rows)
base = summary.iloc[0].Annual_Margin_EUR
standalone = summary.iloc[1].Annual_Margin_EUR
summary['Incremental_vs_PV_EUR'] = np.nan
summary.loc[2:3, 'Incremental_vs_PV_EUR'] = summary.loc[2:3, 'Annual_Margin_EUR']-base
# Separate-assets benchmark uses two independent 5 MW connections.
summary['Difference_vs_separate_assets_EUR'] = np.nan
summary.loc[2:3, 'Difference_vs_separate_assets_EUR'] = summary.loc[2:3, 'Annual_Margin_EUR']-(base+standalone)
# Each added option retains the preceding feasible solution. Allow the
# requested MILP relative gap when comparing independently solved cases.
assert summary.iloc[2].Annual_Margin_EUR >= base-abs(base)*MIP_GAP-0.1
assert summary.iloc[3].Annual_Margin_EUR >= summary.iloc[2].Annual_Margin_EUR-abs(summary.iloc[2].Annual_Margin_EUR)*MIP_GAP-0.1
summary.to_csv(results_folder/'hybrid_scenario_comparison_2025.csv', index=False)
columns = ['Scenario', 'Annual_Margin_EUR', 'PV_curtailed_MWh', 'Export_capture_price_EUR_MWh',
           'Equivalent_cycles', 'Incremental_vs_PV_EUR']
print('\nFINAL SCENARIO COMPARISON\n', summary[columns].round(2).to_string(index=False))
print(f'Additional value of grid charging: EUR {summary.iloc[3].Annual_Margin_EUR-summary.iloc[2].Annual_Margin_EUR:,.2f}')
print(f'Separate assets benchmark (two connections): EUR {base+standalone:,.2f}')
plot_results(summary, cases, figures_folder)
print('\nSTAGE 5 COMPLETED SUCCESSFULLY')
print('Results:', results_folder)
print('Figures:', figures_folder)
# END OF COMPLETE STAGE 5 SCRIPT
