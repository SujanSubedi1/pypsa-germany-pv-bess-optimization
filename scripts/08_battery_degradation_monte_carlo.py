# -*- coding: utf-8 -*-
"""Stage 8: BESS ageing and Monte Carlo investment risk, Germany 2025.
Author: Sujan Subedi
Run the complete file with F5 in Spyder. No main() call or PyPSA solve needed.
Screening model: annual capacity-linked throughput and margin, not cell physics.
All distribution parameters are illustrative, not calibrated probabilities.
"""
# %% 1. Imports and settings
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

print('STAGE 8 STARTED', flush=True)
PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / 'results'
FIGURES = PROJECT / 'figures'
N_SIM = 10000
SEED = 42
REPLACE_AT_THRESHOLD = True  # False: retire at start of year if below threshold
SOH_THRESHOLD = 0.80
REPLACEMENT_ENERGY_COST_FRACTION = 0.65  # fraction of original energy equipment cost
CYCLE_FADE_REFERENCE = 0.20  # 20% initial-capacity loss over reference cycles
BASE_CYCLE_LIFE = 6000.0
BASE_CALENDAR_FADE = 0.01  # fraction of original capacity per year
# Triangular (low, mode, high), illustrative. One draw per project lifetime.
# Inputs are independent; identical draws are used across trading strategies.
RANGES = {
    'Margin_multiplier': (0.60, 1.0, 1.40),
    'Battery_CAPEX_multiplier': (0.75, 1.0, 1.30),
    'OPEX_multiplier': (0.80, 1.0, 1.25),
    'Discount_rate': (0.05, 0.07, 0.10),
    'Calendar_fade_per_year': (0.005, 0.01, 0.02),
    'Cycle_life_to_20pct_fade': (4000., 6000., 8000.),
}
STRATEGIES = ['A_perfect', 'B_cleared', 'C_forecast']
LABELS = ['Perfect foresight', 'Cleared prices', 'Forecast based']
COLORS = ['#546B82', '#25817A', '#BE7A36']

# %% 2. Read exact outputs from previous stages

def locate(name):
    for path in (PROJECT / name, RESULTS / name):
        if path.is_file():
            return path
    raise FileNotFoundError(f'Copy {name} into {PROJECT}')


def load_inputs():
    summary_path = locate('rolling_strategy_comparison_2025.csv')
    rolling_path = locate('rolling_assumptions.json')
    finance_path = locate('financial_assumptions.json')
    print('Stage 7 results:', summary_path, flush=True)
    print('Stage 7 settings:', rolling_path, flush=True)
    print('Stage 6 costs:', finance_path, flush=True)
    summary = pd.read_csv(summary_path)
    required = {'Strategy', 'Annual_Margin_EUR', 'Equivalent_Full_Cycles',
                'Energy_Sold_MWh', 'Final_SOC_MWh'}
    if not required.issubset(summary.columns):
        raise ValueError(f'Missing Stage 7 columns: {required-set(summary.columns)}')
    if len(summary) != 3 or set(summary.Strategy) != set(STRATEGIES):
        raise ValueError('Stage 7 CSV must have exactly the three trading strategies.')
    summary = summary.set_index('Strategy').loc[STRATEGIES]
    for c in required-{'Strategy'}:
        summary[c] = pd.to_numeric(summary[c], errors='raise')
        if not np.isfinite(summary[c]).all():
            raise ValueError(f'Invalid value in {c}')
    rolling = json.loads(rolling_path.read_text(encoding='utf-8-sig'))
    finance = json.loads(finance_path.read_text(encoding='utf-8-sig'))
    for c in ['battery_MW','battery_MWh','grid_MW','round_trip_efficiency']:
        rolling[c] = float(rolling[c])
        if not np.isfinite(rolling[c]) or rolling[c] <= 0:
            raise ValueError(f'Invalid Stage 7 assumption: {c}')
    if rolling['round_trip_efficiency'] > 1:
        raise ValueError('Invalid efficiency')
    for c in ['years','discount_rate','bess_eur_kwh','bess_eur_kw','grid_eur_kw','bess_om','grid_om']:
        finance[c] = float(finance[c])
        if not np.isfinite(finance[c]) or finance[c] < 0:
            raise ValueError(f'Invalid Stage 6 assumption: {c}')
    if not finance['years'].is_integer() or not 1 <= finance['years'] <= 100:
        raise ValueError('Invalid financial lifetime')
    if not np.allclose(summary.Final_SOC_MWh, 0, atol=1e-5, rtol=0):
        raise ValueError('Stage 7 final SOC must be zero')
    if (summary[['Equivalent_Full_Cycles','Energy_Sold_MWh']] < -1e-7).any().any():
        raise ValueError('Negative throughput or cycle count')
    expected_cycles = summary.Energy_Sold_MWh / (np.sqrt(rolling['round_trip_efficiency'])*rolling['battery_MWh'])
    if not np.allclose(expected_cycles, summary.Equivalent_Full_Cycles, atol=1e-4, rtol=1e-7):
        raise ValueError('Stage 7 energy and cycle data do not agree')
    return summary, rolling, finance

# %% 3. Lifetime financial and degradation model

def simulate(margin, cycles, samples, rolling, finance, ageing=True, replace=True):
    """Vectorised annual screening model. Cycles use ORIGINAL rated MWh.
    Annual throughput and margin are scaled by beginning-of-year usable SOH.
    Annual calendar fade and cycle fade are additive fractions of initial capacity.
    Replacement at the START of a year after SOH falls below threshold.
    Fixed O&M based on initial equipment and grid capex, not residual capacity.
    Replacement restores energy capacity only; power equipment is retained.
    """
    m = np.asarray(samples['Margin_multiplier'], float)
    k = np.asarray(samples['Battery_CAPEX_multiplier'], float)
    o = np.asarray(samples['OPEX_multiplier'], float)
    r = np.asarray(samples['Discount_rate'], float)
    cal = np.asarray(samples['Calendar_fade_per_year'], float)
    life = np.asarray(samples['Cycle_life_to_20pct_fade'], float)
    n = len(m)
    years = int(finance['years'])
    if not (all(len(a)==n for a in [k,o,r,cal,life]) and n>0 and
            np.isfinite(np.r_[m,k,o,r,cal,life]).all() and
            min(m.min(),k.min(),o.min(),r.min(),cal.min()) >= 0 and life.min()>0):
        raise ValueError('Invalid financial or degradation samples')
    energy_cost = rolling['battery_MWh'] * 1000 * finance['bess_eur_kwh'] * k
    power_cost = rolling['battery_MW'] * 1000 * finance['bess_eur_kw'] * k
    grid_cost = rolling['grid_MW'] * 1000 * finance['grid_eur_kw']
    capex = energy_cost + power_cost + grid_cost
    fixed_om = o*((energy_cost+power_cost)*finance['bess_om']+grid_cost*finance['grid_om'])
    soh = np.ones(n)
    active = np.ones(n,dtype=bool)
    n_repl = np.zeros(n,dtype=int)
    repl_pv = np.zeros(n)
    npv = -capex.copy()
    cumulative = np.zeros((n,years+1)); cumulative[:,0] = npv
    eoy_soh = np.ones((n,years+1))
    boy_soh = np.ones((n,years))
    annual_margin = np.zeros((n,years))
    annual_cycles = np.zeros((n,years))
    replacements = np.zeros((n,years))
    annual_om = np.zeros((n,years))
    for t in range(years):
        due = active & (soh < SOH_THRESHOLD - 1e-10) if ageing else np.zeros(n,dtype=bool)
        if replace:
            replacements[:,t] = due * energy_cost * REPLACEMENT_ENERGY_COST_FRACTION
            n_repl += due
            soh = np.where(due, 1., soh)
        else:
            active &= ~due
        boy_soh[:,t] = soh
        scale = np.where(active, soh, 0.)
        annual_margin[:,t] = margin*m*scale
        annual_cycles[:,t] = cycles*scale
        annual_om[:,t] = fixed_om*active
        pv_repl = replacements[:,t]/(1+r)**t  # beginning of year t+1
        repl_pv += pv_repl
        npv += (annual_margin[:,t]-annual_om[:,t])/(1+r)**(t+1) - pv_repl
        if ageing:
            fade = cal + CYCLE_FADE_REFERENCE * annual_cycles[:,t]/life
            soh = np.where(active, np.clip(soh-fade,0.,1.),soh)
        eoy_soh[:,t+1] = soh
        cumulative[:,t+1] = npv
    if not np.isfinite(npv).all() or not np.all((eoy_soh>=0)&(eoy_soh<=1)):
        raise ValueError('Invalid simulation output')
    # Independent discounted cash-flow reconstruction (replacement timing differs).
    years_end = np.arange(1,years+1)[None,:]
    check = -capex + np.sum((annual_margin-annual_om)/(1+r[:,None])**years_end - replacements/(1+r[:,None])**(years_end-1),axis=1)
    if not np.allclose(check,npv,atol=1e-6,rtol=1e-10):
        raise ValueError('NPV reconstruction failed')
    return dict(npv=npv, capex=capex, fixed_om=fixed_om, replacements=n_repl,
                replacement_pv=repl_pv, eoy_soh=eoy_soh, boy_soh=boy_soh,
                cumulative=cumulative, annual_margin=annual_margin,
                annual_cycles=annual_cycles, annual_om=annual_om,
                replacement_cost=replacements)


def base_samples(finance):
    return pd.DataFrame([{'Margin_multiplier':1.,'Battery_CAPEX_multiplier':1.,
        'OPEX_multiplier':1.,'Discount_rate':finance['discount_rate'],
        'Calendar_fade_per_year':BASE_CALENDAR_FADE,
        'Cycle_life_to_20pct_fade':BASE_CYCLE_LIFE}])


def draw_samples():
    if N_SIM < 2:
        raise ValueError('N_SIM must be at least 2')
    rng=np.random.default_rng(SEED)
    return pd.DataFrame({name:rng.triangular(*bounds,size=N_SIM) for name,bounds in RANGES.items()})

# %% 4. Output functions

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES/name,dpi=250,bbox_inches='tight')
    plt.show()


def plot_all(base, sims, risks, sensitivity, years):
    fig,ax=plt.subplots(figsize=(10,5))
    for name,label,color in zip(STRATEGIES,LABELS,COLORS):
        ax.plot(np.arange(years+1),100*base[name]['eoy_soh'][0],marker='o',label=label,color=color)
    ax.axhline(100*SOH_THRESHOLD,color='black',ls='--',label='Replacement threshold')
    ax.set(xlabel='Year end',ylabel='State of health (%)',title='Battery capacity fade and replacement (base assumptions)')
    ax.set_ylim(0,105); ax.legend(); ax.grid(alpha=.2)
    save(fig,'22_battery_state_of_health.png')

    fig,ax=plt.subplots(figsize=(10,5))
    all_npv=np.concatenate([sims[s]['npv'] for s in STRATEGIES])/1e6
    bins=np.linspace(all_npv.min(),all_npv.max()+1e-9,65)
    for name,label,color in zip(STRATEGIES,LABELS,COLORS):
        ax.hist(sims[name]['npv']/1e6,bins=bins,alpha=.35,label=label,color=color)
    ax.axvline(0,color='black',ls='--'); ax.legend(); ax.grid(alpha=.2)
    ax.set(xlabel='Lifetime NPV (million EUR)',ylabel='Number of draws',title='Monte Carlo investment risk by trading strategy')
    save(fig,'23_monte_carlo_npv.png')

    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.bar(LABELS,risks['Probability_negative_NPV_pct'],color=COLORS)
    ax.bar_label(bars,fmt='%.1f%%',padding=3); ax.set_ylim(0,110)
    ax.set(ylabel='Share of draws with negative NPV (%)',title='Conditional probability of negative NPV'); ax.grid(axis='y',alpha=.2)
    save(fig,'24_probability_negative_npv.png')

    fig,ax=plt.subplots(figsize=(10,5))
    for name,label,color in zip(STRATEGIES,LABELS,COLORS):
        q=np.percentile(sims[name]['cumulative']/1e6,[5,50,95],axis=0)
        ax.plot(range(years+1),q[1],label=label,color=color)
        ax.fill_between(range(years+1),q[0],q[2],color=color,alpha=.13)
    ax.axhline(0,color='black',ls='--'); ax.legend(); ax.grid(alpha=.2)
    ax.set(xlabel='Year end',ylabel='Cumulative discounted cash flow (million EUR)',title='Median and 5th–95th percentile financial paths')
    save(fig,'25_discounted_cashflow_uncertainty.png')

    fig,ax=plt.subplots(figsize=(10,6))
    pivot=sensitivity.pivot(index='Input',columns='Strategy',values='Spearman_rho').reindex(columns=STRATEGIES)
    pivot=pivot.loc[pivot.abs().max(axis=1).sort_values().index]
    y=np.arange(len(pivot)); w=.23
    for i,(name,label,color) in enumerate(zip(STRATEGIES,LABELS,COLORS)):
        ax.barh(y+(i-1)*w,pivot[name],height=w,label=label,color=color)
    ax.set_yticks(y,pivot.index.str.replace('_',' ')); ax.axvline(0,color='black',lw=.8)
    ax.set_xlim(-1,1); ax.legend(); ax.grid(axis='x',alpha=.2)
    ax.set(xlabel='Spearman rank correlation with NPV',title='Global rank sensitivity (illustrative independent inputs)')
    save(fig,'26_spearman_sensitivity.png')

# %% 5. EXECUTION — runs automatically in Spyder
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
summary, rolling, finance = load_inputs()
if not (0 < SOH_THRESHOLD < 1 and 0 <= CYCLE_FADE_REFERENCE <= 1 and REPLACEMENT_ENERGY_COST_FRACTION >= 0):
    raise ValueError('Invalid ageing settings')
# Preserve Stage 6 discount assumption as the triangular mode when edited.
lo,_,hi=RANGES['Discount_rate']
if not lo <= finance['discount_rate'] <= hi:
    raise ValueError('Stage 6 discount rate outside Monte Carlo range; update RANGES')
RANGES['Discount_rate']=(lo,finance['discount_rate'],hi)
print(f"Battery: {rolling['battery_MW']:g} MW / {rolling['battery_MWh']:g} MWh; grid: {rolling['grid_MW']:g} MW")
print(summary[['Annual_Margin_EUR','Equivalent_Full_Cycles']].round(2).to_string())
print(f'Running {N_SIM:,} paired uncertainty draws per strategy...',flush=True)
samples=draw_samples()
base={}; sims={}; risk_rows=[]; sens_rows=[]; base_rows=[]; paths=[]; draw_rows=[]
years=int(finance['years'])
for name in STRATEGIES:
    margin=float(summary.loc[name,'Annual_Margin_EUR'])
    cycles=float(summary.loc[name,'Equivalent_Full_Cycles'])
    b=simulate(margin,cycles,base_samples(finance),rolling,finance,replace=REPLACE_AT_THRESHOLD)
    no_age=simulate(margin,cycles,base_samples(finance),rolling,finance,ageing=False,replace=False)
    # Independent annuity benchmark for the no-age case.
    assert np.isclose(no_age['npv'][0], -no_age['capex'][0] + sum((margin-no_age['fixed_om'][0])/(1+finance['discount_rate'])**t for t in range(1,years+1)))
    s=simulate(margin,cycles,samples,rolling,finance,replace=REPLACE_AT_THRESHOLD)
    base[name]=b; sims[name]=s
    p=np.percentile(s['npv'],[5,50,95])
    risk_rows.append(dict(Strategy=name,Draws=N_SIM,Mean_NPV_EUR=s['npv'].mean(),Std_NPV_EUR=s['npv'].std(ddof=1),P05_NPV_EUR=p[0],Median_NPV_EUR=p[1],P95_NPV_EUR=p[2],Probability_negative_NPV_pct=100*np.mean(s['npv']<0),Probability_replacement_pct=100*np.mean(s['replacements']>0),Mean_replacements=s['replacements'].mean()))
    base_rows.append(dict(Strategy=name,Year1_margin_EUR=margin,Year1_cycles=cycles,Initial_CAPEX_EUR=b['capex'][0],Annual_fixed_OPEX_EUR=b['fixed_om'][0],NPV_without_ageing_EUR=no_age['npv'][0],NPV_with_ageing_EUR=b['npv'][0],Ageing_NPV_difference_EUR=b['npv'][0]-no_age['npv'][0],Replacement_count=int(b['replacements'][0]),Replacement_PV_EUR=b['replacement_pv'][0],Final_SOH_pct=100*b['eoy_soh'][0,-1]))
    for t in range(years):
        paths.append(dict(Strategy=name,Year=t+1,Beginning_SOH_pct=100*b['boy_soh'][0,t],Ending_SOH_pct=100*b['eoy_soh'][0,t+1],Ending_usable_MWh=rolling['battery_MWh']*b['eoy_soh'][0,t+1],Margin_EUR=b['annual_margin'][0,t],EFC_original_capacity=b['annual_cycles'][0,t],Fixed_OPEX_EUR=b['annual_om'][0,t],Replacement_at_start_EUR=b['replacement_cost'][0,t],Cumulative_discounted_CF_EUR=b['cumulative'][0,t+1]))
    draw_rows.append(samples.assign(Draw=np.arange(1,N_SIM+1),Strategy=name,NPV_EUR=s['npv'],Replacement_count=s['replacements'],Final_SOH_pct=100*s['eoy_soh'][:,-1]))
    for col in samples:
        rho,pval=spearmanr(samples[col],s['npv']) if samples[col].nunique()>1 and np.ptp(s['npv'])>0 else (np.nan,np.nan)
        sens_rows.append(dict(Strategy=name,Input=col,Spearman_rho=rho,p_value=pval))
    print(f'{name}: median NPV EUR {p[1]:,.0f}; negative NPV {100*np.mean(s["npv"]<0):.1f}%',flush=True)
risks=pd.DataFrame(risk_rows)
sensitivity=pd.DataFrame(sens_rows)
base_summary=pd.DataFrame(base_rows)
base_summary.to_csv(RESULTS/'degradation_base_case.csv',index=False)
pd.DataFrame(paths).to_csv(RESULTS/'battery_lifetime_cashflows.csv',index=False)
risks.to_csv(RESULTS/'monte_carlo_risk_summary.csv',index=False)
pd.concat(draw_rows,ignore_index=True).to_csv(RESULTS/'monte_carlo_draws.csv',index=False)
sensitivity.to_csv(RESULTS/'spearman_sensitivity.csv',index=False)
# Paired comparisons: same uncertainty draw for each strategy.
paired=pd.DataFrame({'Draw':np.arange(1,N_SIM+1),'B_minus_A_NPV_EUR':sims['B_cleared']['npv']-sims['A_perfect']['npv'],'C_minus_A_NPV_EUR':sims['C_forecast']['npv']-sims['A_perfect']['npv'],'C_minus_B_NPV_EUR':sims['C_forecast']['npv']-sims['B_cleared']['npv']})
paired.to_csv(RESULTS/'paired_strategy_npv_differences.csv',index=False)
metadata=dict(seed=SEED,draws_per_strategy=N_SIM,triangular_ranges=RANGES,base_calendar_fade=BASE_CALENDAR_FADE,base_cycle_life=BASE_CYCLE_LIFE,cycle_fade_reference=CYCLE_FADE_REFERENCE,replacement_threshold=SOH_THRESHOLD,replacement_enabled=REPLACE_AT_THRESHOLD,replacement_energy_cost_fraction=REPLACEMENT_ENERGY_COST_FRACTION,finance=finance,rolling=rolling,model='Annual additive fade relative to initial rated capacity; annual throughput and margin scale with beginning SOH. No additional Stage 6 margin decline applied. Replacement at start of next year restores SOH; if disabled, retire at threshold. No dispatch re-optimization, chemistry-specific calibration, tax, financing, salvage, variable fees or separate replacement downtime. Real lifetime multipliers held fixed, independent draws paired across strategies. Not a forecast probability.')
(RESULTS/'monte_carlo_assumptions.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('\nBASE CASE\n',base_summary.round(2).to_string(index=False),flush=True)
print('\nMONTE CARLO SUMMARY\n',risks.round(2).to_string(index=False),flush=True)
plot_all(base,sims,risks,sensitivity,years)
print('\nSTAGE 8 COMPLETED SUCCESSFULLY',flush=True)
print('Results:',RESULTS,'\nFigures:',FIGURES,flush=True)
# END OF COMPLETE STAGE 8 SCRIPT
