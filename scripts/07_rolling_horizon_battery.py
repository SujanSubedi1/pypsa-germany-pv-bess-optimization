# -*- coding: utf-8 -*-
"""Stage 7: Rolling-horizon BESS dispatch, German market 2025.
Author: Sujan Subedi
Run the complete file (F5) in Spyder. No main() call is necessary.
Reuses Stage 3 PyPSA dispatch; daily MILPs use SciPy/HiGHS directly.
"""

# %% 1. Imports and settings
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

POWER_MW = 5.0
ENERGY_MWH = 10.0
GRID_MW = 5.0
ROUND_TRIP_EFFICIENCY = 0.90
ETA = np.sqrt(ROUND_TRIP_EFFICIENCY)
DT = 1.0
MIP_GAP = 0.0001
TOL = 1e-5
TZ = 'Europe/Berlin'
# If Stage 3 output is absent, independently solve the full year with HiGHS.
ALLOW_FULL_YEAR_FALLBACK = False

# %% 2. Read and validate inputs

def locate(folder, name, required=True):
    for path in (folder / name, folder / 'results' / name):
        if path.is_file():
            return path
    if required:
        raise FileNotFoundError(f'Copy {name} into {folder}')
    return None


def load_prices(path):
    df = pd.read_csv(path, parse_dates=['Timestamp_UTC'],
                     index_col='Timestamp_UTC')
    p = df['Price_EUR_MWh'].astype(float)
    p.index = p.index.rename('snapshot')
    expected = pd.date_range('2024-12-31 23:00', periods=8760,
                             freq='h', name='snapshot')
    if not p.index.equals(expected) or not np.isfinite(p).all():
        raise ValueError('Expected 8760 consecutive finite UTC hours for local 2025.')
    return p


# %% 3. Mathematical dispatch model (SciPy + HiGHS)

def solve_dispatch(planned_prices, initial_soc=0.0, terminal_soc=0.0,
                   binary_all=True):
    """Minimize purchase costs minus sales, with physical SOC constraints.
    Inputs are prices available to the planning algorithm, not settlement prices.
    SOC is internal energy at the END of each interval.
    """
    p = np.asarray(planned_prices, dtype=float)
    n = len(p)
    if n == 0 or not np.isfinite(p).all():
        raise ValueError('Invalid planning prices')
    if not -TOL <= initial_soc <= ENERGY_MWH + TOL:
        raise ValueError('Invalid initial SOC')
    initial_soc = float(np.clip(initial_soc, 0, ENERGY_MWH))
    # Variables [charge(0:n), discharge(n:2n), soc(2n:3n), mode(3n:4n)]
    cap = min(POWER_MW, GRID_MW)
    c = np.r_[p * DT, -p * DT, np.zeros(2*n)]
    lb = np.zeros(4*n)
    ub = np.r_[np.full(2*n, cap), np.full(n, ENERGY_MWH), np.ones(n)]
    if terminal_soc is not None:
        lb[3*n-1] = ub[3*n-1] = terminal_soc
    integer = np.zeros(4*n, dtype=int)
    # All daily hours are binary. For the full-year fallback only, use the
    # same non-positive-price shortcut as Stage 3. Validate every hour below.
    integer[3*n:] = 1 if binary_all else (p <= 0).astype(int)

    t = np.arange(n)
    # SOC[t] - SOC[t-1] - eta*charge*dt + discharge*dt/eta = 0
    rows = np.r_[t, t, t, t[1:], n+t, n+t, 2*n+t, 2*n+t]
    cols = np.r_[t, n+t, 2*n+t, 2*n+t[:-1], t, 3*n+t, n+t, 3*n+t]
    vals = np.r_[np.full(n,-ETA*DT), np.full(n,DT/ETA), np.ones(n),
                 -np.ones(n-1), np.ones(n), np.full(n,-cap),
                 np.ones(n), np.full(n,cap)]
    matrix = coo_matrix((vals, (rows, cols)), shape=(3*n,4*n)).tocsc()
    rhs = np.zeros(n)
    rhs[0] = initial_soc
    constraint = LinearConstraint(matrix,
        np.r_[rhs, np.full(2*n,-np.inf)],
        np.r_[rhs, np.zeros(n), np.full(n,cap)])
    result = milp(c, integrality=integer, bounds=Bounds(lb,ub),
                  constraints=constraint, options={'mip_rel_gap': MIP_GAP})
    if not result.success or result.x is None:
        raise RuntimeError(f'HiGHS optimization failed: {result.message}')
    x = result.x
    out = pd.DataFrame({'Charging_MW':x[:n], 'Discharging_MW':x[n:2*n],
                        'SOC_MWh':x[2*n:3*n]}, index=planned_prices.index)
    # Remove negligible numerical residues only.
    out = out.mask(out.abs() < 1e-9, 0.0)
    validate_dispatch(out, initial_soc, terminal_soc)
    return out


def validate_dispatch(d, initial_soc=0.0, terminal_soc=0.0):
    ch = d['Charging_MW'].to_numpy(float)
    dis = d['Discharging_MW'].to_numpy(float)
    soc = d['SOC_MWh'].to_numpy(float)
    cap = min(POWER_MW, GRID_MW)
    if not np.isfinite(np.r_[ch,dis,soc]).all():
        raise ValueError('Non-finite dispatch')
    if min(ch.min(), dis.min(), soc.min()) < -TOL:
        raise ValueError('Negative charging, discharging or SOC')
    if max(ch.max(), dis.max()) > cap + TOL or soc.max() > ENERGY_MWH + TOL:
        raise ValueError('Battery or grid limits violated')
    if np.any((ch > TOL) & (dis > TOL)):
        raise ValueError('Simultaneous charging/discharging detected')
    expected = np.r_[initial_soc,soc[:-1]] + ETA*ch*DT - dis*DT/ETA
    if not np.allclose(soc, expected, atol=TOL, rtol=0):
        raise ValueError('SOC energy balance failed; verify Stage 3 settings')
    if terminal_soc is not None and abs(soc[-1]-terminal_soc) > TOL:
        raise ValueError('Final SOC condition failed')


def settle(dispatch, actual_prices, planning_prices=None):
    if not dispatch.index.equals(actual_prices.index):
        raise ValueError('Dispatch and actual prices do not align')
    d = dispatch.copy()
    d['Price_EUR_MWh'] = actual_prices
    if planning_prices is not None:
        d['Planning_Price_EUR_MWh'] = planning_prices
    net_import = d['Charging_MW'] - d['Discharging_MW']
    d['Market_Import_MW'] = net_import.clip(lower=0)
    d['Market_Export_MW'] = (-net_import).clip(lower=0)
    d['Purchase_Cost_EUR'] = d['Market_Import_MW'] * actual_prices * DT
    d['Sales_Revenue_EUR'] = d['Market_Export_MW'] * actual_prices * DT
    d['Net_Margin_EUR'] = d['Sales_Revenue_EUR'] - d['Purchase_Cost_EUR']
    d['Cumulative_Margin_EUR'] = d['Net_Margin_EUR'].cumsum()
    return d


# %% 4. Retrieve Stage 3 perfect-foresight benchmark

def perfect_foresight(prices, benchmark_path):
    if benchmark_path is not None:
        print('Reading Stage 3 PyPSA benchmark:', benchmark_path, flush=True)
        raw = pd.read_csv(benchmark_path, parse_dates=['Timestamp_UTC'],
                          index_col='Timestamp_UTC')
        raw.index = raw.index.rename('snapshot')
        if not raw.index.equals(prices.index):
            raise ValueError('Stage 3 timestamps do not match price data.')
        if not np.allclose(raw['Price_EUR_MWh'], prices, atol=1e-7, rtol=0):
            raise ValueError('Stage 3 prices do not match price data.')
        dispatch = raw[['Charging_MW','Discharging_MW','SOC_MWh']].copy()
        validate_dispatch(dispatch)
        settled = settle(dispatch, prices, prices)
        if 'Net_Margin_EUR' in raw and not np.allclose(
                raw['Net_Margin_EUR'], settled['Net_Margin_EUR'], atol=.01, rtol=0):
            raise ValueError('Stage 3 settlement mismatch.')
        return settled, 'Stage 3 PyPSA/HiGHS dispatch (validated feasible benchmark)'
    if not ALLOW_FULL_YEAR_FALLBACK:
        raise FileNotFoundError('Copy annual_battery_dispatch_2025.csv from Stage 3.')
    print('Stage 3 file absent: solving full-year HiGHS benchmark.', flush=True)
    d = solve_dispatch(prices, binary_all=False)
    return settle(d, prices, prices), 'Independent full-year SciPy/HiGHS solve'


# %% 5. Rolling optimization with no look-ahead leakage

def delivery_days(index):
    local = index.tz_localize('UTC').tz_convert(TZ)
    # Group by German local date; DST days naturally contain 23 or 25 hours.
    return [pd.DatetimeIndex(g.values, name=index.name) for _,g in
            pd.Series(index, index=index).groupby(local.date, sort=True)]


def persistence(source, target_index):
    """Repeat previously published hourly profile by German local clock hour.
    Duplicate autumn hour is averaged; absent spring hour is interpolated.
    """
    h = source.index.tz_localize('UTC').tz_convert(TZ).hour
    profile = source.groupby(h).mean().reindex(range(24))
    profile = profile.interpolate(limit_direction='both')
    target_hours = target_index.tz_localize('UTC').tz_convert(TZ).hour
    return pd.Series(profile.loc[target_hours].to_numpy(), index=target_index,
                     name='Planning_Price_EUR_MWh')


def rolling_dispatch(prices, strategy):
    days = delivery_days(prices.index)
    initial = 0.0
    blocks = []
    plans = []
    for i, current in enumerate(days):
        actual = prices.loc[current]
        if strategy == 'forecast' and i == 0:
            # No previous day is provided by the input dataset. Cold start idle.
            executed = pd.DataFrame(0.0, index=current,
                columns=['Charging_MW','Discharging_MW','SOC_MWh'])
            first_plan = pd.Series(np.nan, index=current)
        else:
            if strategy == 'cleared':
                # Current delivery day's prices known after its auction.
                latest_known = actual
                first_plan = actual.copy()
            elif strategy == 'forecast':
                # Previous delivery day's auction was published BEFORE the
                # current delivery day's auction gate closure.
                latest_known = prices.loc[days[i-1]]
                first_plan = persistence(latest_known, current)
            else:
                raise ValueError('Unknown rolling strategy')
            if i+1 < len(days):
                # Use only latest-known prices for the second day, never actual
                # future prices. Empty terminal SOC at the end of look-ahead.
                second_plan = persistence(latest_known, days[i+1])
                horizon = pd.concat([first_plan, second_plan])
            else:
                horizon = first_plan
            plan = solve_dispatch(horizon, initial_soc=initial, terminal_soc=0.0)
            executed = plan.loc[current].copy()
        initial = float(executed['SOC_MWh'].iloc[-1])
        blocks.append(executed)
        plans.append(first_plan)
        if (i+1) % 30 == 0 or i+1 == len(days):
            print(f'{strategy}: {i+1}/{len(days)} delivery days complete', flush=True)
    d = pd.concat(blocks)
    forecast = pd.concat(plans)
    validate_dispatch(d)
    return settle(d, prices, forecast)


# %% 6. Performance metrics and plotting

def metrics(d, label, benchmark):
    purchased = d['Market_Import_MW'].sum()*DT
    sold = d['Market_Export_MW'].sum()*DT
    margin = d['Net_Margin_EUR'].sum()
    purchase = d['Purchase_Cost_EUR'].sum()
    revenue = d['Sales_Revenue_EUR'].sum()
    error = (d['Planning_Price_EUR_MWh'] - d['Price_EUR_MWh']).dropna()
    return {'Strategy':label, 'Annual_Margin_EUR':margin,
        'Benchmark_Capture_Percent':100*margin/benchmark if benchmark>0 else np.nan,
        'Margin_Gap_EUR':benchmark-margin,
        'Energy_Purchased_MWh':purchased, 'Energy_Sold_MWh':sold,
        'Purchase_Cost_EUR':purchase, 'Sales_Revenue_EUR':revenue,
        'Equivalent_Full_Cycles':sold/ETA/ENERGY_MWH,
        'Average_Purchase_Price_EUR_MWh':purchase/purchased if purchased>0 else np.nan,
        'Average_Selling_Price_EUR_MWh':revenue/sold if sold>0 else np.nan,
        'Planning_Price_MAE_EUR_MWh':error.abs().mean(),
        'Planning_Price_RMSE_EUR_MWh':np.sqrt((error**2).mean()),
        'Scored_Price_Hours':len(error), 'Final_SOC_MWh':d['SOC_MWh'].iloc[-1]}


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder/name, dpi=250, bbox_inches='tight')


def plot_results(runs, summary, monthly, folder):
    colors = ['#546B82','#25817A','#BE7A36']
    labels = ['A: Perfect foresight','B: Cleared prices','C: Forecast based']
    fig,ax = plt.subplots(figsize=(9,5))
    bars = ax.bar(labels, summary['Annual_Margin_EUR']/1000, color=colors)
    ax.bar_label(bars, fmt='%.1f', padding=4)
    ax.axhline(0,color='black',lw=.8); ax.margins(y=.15)
    ax.set_ylabel('Annual trading margin (kEUR)'); ax.set_title('Information value in battery arbitrage')
    ax.grid(axis='y',alpha=.2); save_figure(fig,folder,'17_strategy_annual_margin.png')

    fig,ax = plt.subplots(figsize=(12,5))
    for (name,d),color,label in zip(runs.items(),colors,labels):
        x = d.index.tz_localize('UTC').tz_convert(TZ)
        ax.plot(x,d['Cumulative_Margin_EUR']/1000,label=label,color=color,lw=1.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b',tz=x.tz))
    ax.set_ylabel('Cumulative margin (kEUR)'); ax.set_title('Trading margin through 2025')
    ax.legend(); ax.grid(alpha=.2); save_figure(fig,folder,'18_strategy_cumulative_margin.png')

    fig,ax = plt.subplots(figsize=(12,5))
    x = np.arange(12)
    for i,(name,color,label) in enumerate(zip(runs,colors,labels)):
        ax.bar(x+(i-1)*.25,monthly[name].values/1000,width=.24,color=color,label=label)
    ax.set_xticks(x, ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
    ax.axhline(0,color='black',lw=.8); ax.legend(); ax.grid(axis='y',alpha=.2)
    ax.set_ylabel('Monthly margin (kEUR)'); ax.set_title('Monthly strategy performance')
    save_figure(fig,folder,'19_strategy_monthly_margin.png')

    # A fixed example week, not selected using future profitability.
    forecast = runs['C_forecast']
    local = forecast.index.tz_localize('UTC').tz_convert(TZ)
    mask = (local.date >= pd.Timestamp('2025-06-01').date()) & (local.date <= pd.Timestamp('2025-06-07').date())
    week = forecast.loc[mask]
    x = np.arange(len(week))
    fig,axes = plt.subplots(3,1,figsize=(14,9),sharex=True)
    axes[0].step(x,week['Price_EUR_MWh'],where='post',label='Actual settlement price',color=colors[0])
    axes[0].step(x,week['Planning_Price_EUR_MWh'],where='post',label='Pre-auction forecast',color=colors[2],alpha=.85)
    axes[0].set_ylabel('EUR/MWh'); axes[0].legend()
    for (name,d),color,label in zip(runs.items(),colors,labels):
        w=d.loc[week.index]
        axes[1].step(x,w['Discharging_MW']-w['Charging_MW'],where='post',label=label,color=color,alpha=.85)
        axes[2].plot(x+1,w['SOC_MWh'],label=label,color=color)
    axes[1].set_ylabel('Net power (MW)'); axes[1].axhline(0,color='black',lw=.7); axes[1].legend(ncol=3)
    axes[2].set_ylabel('End-of-hour SOC (MWh)'); axes[2].set_ylim(-.2,ENERGY_MWH*1.1)
    axes[2].set_xticks(np.arange(0,len(week),24), [f'{i+1} Jun' for i in range(len(week[::24]))])
    axes[2].set_xlabel('German local delivery time')
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle('June example: forecast errors, dispatch and SOC')
    save_figure(fig,folder,'20_rolling_dispatch_week.png')

    valid = forecast['Planning_Price_EUR_MWh'].notna()
    actual = forecast.loc[valid,'Price_EUR_MWh']; predicted = forecast.loc[valid,'Planning_Price_EUR_MWh']
    fig,ax = plt.subplots(figsize=(7,6))
    ax.scatter(actual,predicted,s=6,alpha=.2,color=colors[2])
    lo=min(actual.min(),predicted.min()); hi=max(actual.max(),predicted.max())
    ax.plot([lo,hi],[lo,hi],ls='--',color='black',label='Perfect forecast')
    ax.set(xlabel='Actual price (EUR/MWh)',ylabel='Forecast price (EUR/MWh)',title='Persistence forecast accuracy')
    ax.legend(); ax.grid(alpha=.2); save_figure(fig,folder,'21_forecast_accuracy.png')
    plt.show()


# %% 7. EXECUTE entire Stage 7 analysis (no main() required)
print('\nSTAGE 7 STARTED', flush=True)
project = Path(__file__).resolve().parents[1]
results_folder = project/'results'; results_folder.mkdir(exist_ok=True)
figures_folder = project/'figures'; figures_folder.mkdir(exist_ok=True)
prices = load_prices(locate(project,'cleaned_prices_2025.csv'))
benchmark_path = locate(project,'annual_battery_dispatch_2025.csv',required=False)
print(f'Loaded {len(prices)} hours; average {prices.mean():.2f} EUR/MWh',flush=True)
print('Local day lengths:',pd.Series([len(d) for d in delivery_days(prices.index)]).value_counts().sort_index().to_dict(),flush=True)

perfect, benchmark_source = perfect_foresight(prices,benchmark_path)
print(f'Perfect-foresight benchmark: EUR {perfect.Net_Margin_EUR.sum():,.2f}',flush=True)
cleared = rolling_dispatch(prices,'cleared')
forecast = rolling_dispatch(prices,'forecast')
runs = {'A_perfect':perfect,'B_cleared':cleared,'C_forecast':forecast}
benchmark = perfect['Net_Margin_EUR'].sum()
summary = pd.DataFrame([metrics(d,name,benchmark) for name,d in runs.items()])
# Full-year benchmark is solved to a relative MIP gap, not necessarily exact.
# Small differences may reflect solver tolerances; larger ones need investigation.
for name,d in runs.items():
    if d['Net_Margin_EUR'].sum() > benchmark + max(1.0,abs(benchmark)*2*MIP_GAP):
        raise ValueError(f'{name} exceeds full-year benchmark. Check model comparability.')
    d.to_csv(results_folder/f'{name}_dispatch_2025.csv',index_label='Timestamp_UTC')
monthly = pd.DataFrame({name:d['Net_Margin_EUR'].groupby(
    d.index.tz_localize('UTC').tz_convert(TZ).month).sum() for name,d in runs.items()})
monthly.index.name='Month'
summary.to_csv(results_folder/'rolling_strategy_comparison_2025.csv',index=False)
monthly.to_csv(results_folder/'rolling_monthly_margin_2025.csv')
metadata = {'benchmark_source':benchmark_source,'battery_MW':POWER_MW,'battery_MWh':ENERGY_MWH,
    'grid_MW':GRID_MW,'round_trip_efficiency':ROUND_TRIP_EFFICIENCY,'mip_rel_gap':MIP_GAP,
    'horizon':'current plus next local delivery day; execute first only; look-ahead terminal SOC zero',
    'forecast':'previous published local hourly profile; cold-start first day idle; no future realized prices',
    'cleared':'known current delivery prices after auction; not a pre-auction bidding strategy',
    'settlement':'actual hourly price, full scheduled quantity assumed accepted; no fees or bid/imbalance modeling'}
(results_folder/'rolling_assumptions.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('\nSTRATEGY COMPARISON\n',summary[['Strategy','Annual_Margin_EUR','Benchmark_Capture_Percent',
    'Equivalent_Full_Cycles','Planning_Price_MAE_EUR_MWh','Scored_Price_Hours']].round(2).to_string(index=False),flush=True)
plot_results(runs,summary,monthly,figures_folder)
print('\nResults:',results_folder,'\nFigures:',figures_folder,flush=True)
print('STAGE 7 COMPLETED SUCCESSFULLY',flush=True)
# END OF COMPLETE STAGE 7 SCRIPT
