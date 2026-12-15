# -*- coding: utf-8 -*-
"""Stage 6: financial screening of Stage 4 and Stage 5 results.
Author: Sujan Subedi
Run the whole file (F5) in Spyder. No PyPSA solve or main() call is needed.
All costs are illustrative real EUR, not vendor quotes.
"""
# %% 1. Imports and assumptions
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print('STAGE 6 STARTED', flush=True)
PROJECT = Path(__file__).resolve().parents[1]
# Read Stage 4 and 5 outputs from the shared results directory.
SIZING_FILE = PROJECT / 'results' / 'battery_sizing_2025.csv'
HYBRID_FILE = PROJECT / 'results' / 'hybrid_scenario_comparison_2025.csv'
RESULTS = PROJECT / 'results'
FIGURES = PROJECT / 'figures'
YEARS = 15
RATE = 0.07
PV_EUR_KWP = 800.0
BESS_EUR_KWH = 150.0
BESS_EUR_KW = 150.0
GRID_EUR_KW = 100.0
PV_OM = 0.015
BESS_OM = 0.02
GRID_OM = 0.01
PV_MARGIN_DECLINE = 0.005
BESS_MARGIN_DECLINE = 0.02
STAGE4_GRID_MW = 10.0  # fixed shared assumption from Stage 4, not battery rating
# Multipliers for future real margins and equipment CAPEX (grid cost unchanged).
MARGIN_FACTORS = [0.6, 0.8, 1.0, 1.2, 1.4]
CAPEX_FACTORS = [0.6, 0.8, 1.0, 1.2, 1.4]
DISCOUNT_RATES = sorted(set([0.05, 0.07, 0.10, RATE]))

# %% 2. Financial functions

def npv(cash, rate):
    cash = np.asarray(cash, dtype=float)
    return float(np.sum(cash / (1 + rate)**np.arange(len(cash))))


def irr(cash):
    """Unique IRR for a conventional, single-sign-change cash flow; else NaN."""
    cash = np.asarray(cash, dtype=float)
    signs = np.sign(cash[cash != 0])
    if len(signs) < 2 or cash[0] >= 0 or np.sum(signs[1:] != signs[:-1]) != 1:
        return np.nan
    lo, hi = -0.999, 1.0
    while npv(cash, hi) > 0 and hi < 1e6:
        hi *= 2
    if npv(cash, lo) < 0 or npv(cash, hi) > 0:
        return np.nan
    for _ in range(120):
        mid = (lo + hi)/2
        if npv(cash, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def payback(cash, rate=0):
    """First cumulative cash flow crossing, interpolated within year."""
    cash = np.asarray(cash, dtype=float) / (1+rate)**np.arange(len(cash))
    if cash[0] >= 0:
        return np.nan
    running = np.cumsum(cash)
    for t in range(1, len(cash)):
        if running[t] >= 0 and running[t-1] < 0:
            return t-1 + (-running[t-1])/cash[t]
    return np.nan


def evaluate(cash, rate=RATE):
    return {'NPV_EUR': npv(cash, rate), 'IRR_pct': 100*irr(cash),
            'Simple_payback_years': payback(cash),
            'Discounted_payback_years': payback(cash, rate)}


def read_input(path, columns):
    if not path.is_file():
        raise FileNotFoundError(f'Missing upstream result: {path}')
    df = pd.read_csv(path)
    absent = set(columns) - set(df.columns)
    if absent:
        raise ValueError(f'{path.name}: missing columns {sorted(absent)}')
    for c in columns:
        if c != 'Scenario':
            df[c] = pd.to_numeric(df[c], errors='raise')
            if not np.isfinite(df[c]).all():
                raise ValueError(f'{path.name}: invalid values in {c}')
    return df


def project_row(name, family, pv, power, energy, grid, margin, cycles, pv_base):
    """Hybrid margin split: PV-only baseline + incremental storage margin."""
    return dict(Project=name, Family=family, PV_MWp=pv, Battery_MW=power,
                Battery_MWh=energy, Grid_MW=grid, Annual_Margin_EUR=margin,
                Equivalent_cycles=cycles, PV_baseline_margin_EUR=pv_base,
                Battery_increment_margin_EUR=margin-pv_base)


def cashflows(row, capex_factor=1.0, margin_factor=1.0):
    pv_capex = row['PV_MWp']*1000*PV_EUR_KWP*capex_factor
    bess_capex = (row['Battery_MW']*1000*BESS_EUR_KW +
                  row['Battery_MWh']*1000*BESS_EUR_KWH)*capex_factor
    grid_capex = row['Grid_MW']*1000*GRID_EUR_KW
    capex = pv_capex+bess_capex+grid_capex
    om = pv_capex*PV_OM+bess_capex*BESS_OM+grid_capex*GRID_OM
    years = np.arange(YEARS)
    # Reduced margins approximate degradation; no dispatch re-optimization.
    pv_margin = row['PV_baseline_margin_EUR']*(1-PV_MARGIN_DECLINE)**years
    storage_margin = row['Battery_increment_margin_EUR']*(1-BESS_MARGIN_DECLINE)**years
    revenue = margin_factor*(pv_margin+storage_margin)
    cash = np.r_[-capex, revenue-om]
    # Break-even total CAPEX at fixed projected annual O&M (not a cost quote).
    breakeven = npv(np.r_[0, revenue-om], RATE)
    return cash, dict(PV_CAPEX_EUR=pv_capex, BESS_CAPEX_EUR=bess_capex,
                      Grid_CAPEX_EUR=grid_capex, Total_CAPEX_EUR=capex,
                      Annual_fixed_OPEX_EUR=om, Year1_cash_flow_EUR=cash[1],
                      Break_even_total_CAPEX_fixed_OPEX_EUR=breakeven)

# %% 3. Read Stage 4 and Stage 5 outputs

def load_projects():
    sizing = read_input(SIZING_FILE, ['Power_MW','Capacity_MWh','Duration_h',
                                     'Annual_Margin_EUR','Equivalent_Full_Cycles'])
    hybrid = read_input(HYBRID_FILE, ['Scenario','PV_MWp','Battery_MW','Battery_MWh',
                                     'Grid_MW','Annual_Margin_EUR','Equivalent_cycles'])
    expected = {(p,h) for p in (2.5,5.,10.) for h in (1.,2.,4.)}
    got = set(zip(sizing.Power_MW,sizing.Duration_h))
    if got != expected or len(sizing) != len(expected):
        raise ValueError('Stage 4 must contain all nine distinct sizing scenarios.')
    if not np.allclose(sizing.Capacity_MWh,sizing.Power_MW*sizing.Duration_h):
        raise ValueError('Inconsistent sizing capacities.')
    names = ['A_PV_only','B_BESS_only','C_PV_BESS_solar','D_PV_BESS_grid']
    if set(hybrid.Scenario) != set(names) or len(hybrid) != 4:
        raise ValueError('Stage 5 must contain all four distinct scenarios.')
    hybrid = hybrid.set_index('Scenario').loc[names]
    a,b,c,d = [hybrid.loc[name] for name in names]
    if not (a.PV_MWp > 0 and a.Battery_MW == a.Battery_MWh == 0 and
            b.PV_MWp == 0 and b.Battery_MW > 0 and b.Battery_MWh > 0 and
            c.PV_MWp == d.PV_MWp == a.PV_MWp and
            c.Battery_MW == d.Battery_MW == b.Battery_MW and
            c.Battery_MWh == d.Battery_MWh == b.Battery_MWh and
            np.allclose(hybrid.Grid_MW,a.Grid_MW)):
        raise ValueError('Stage 5 capacities do not match comparable scenario assumptions.')
    if (sizing.Power_MW > STAGE4_GRID_MW).any():
        raise ValueError('Stage 4 grid assumption is inconsistent with sizing.')
    if (hybrid[['PV_MWp','Battery_MW','Battery_MWh','Grid_MW','Equivalent_cycles']] < 0).any().any():
        raise ValueError('Negative capacity or cycle count.')
    if (sizing.Equivalent_Full_Cycles < 0).any():
        raise ValueError('Negative cycle count.')
    rows = []
    for r in sizing.sort_values(['Power_MW','Duration_h']).itertuples():
        rows.append(project_row(f'{r.Power_MW:g} MW / {r.Capacity_MWh:g} MWh',
                    'Sizing',0,r.Power_MW,r.Capacity_MWh,STAGE4_GRID_MW,
                    r.Annual_Margin_EUR,r.Equivalent_Full_Cycles,0))
    for name,r in hybrid.iterrows():
        rows.append(project_row(name,'Hybrid',r.PV_MWp,r.Battery_MW,r.Battery_MWh,
                    r.Grid_MW,r.Annual_Margin_EUR,r.Equivalent_cycles,
                    a.Annual_Margin_EUR if r.PV_MWp else 0))
    return rows

# %% 4. Plotting functions

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES/name, dpi=250, bbox_inches='tight')
    plt.show()


def plot_all(summary, cash_table, increments, sensitivity):
    sizing = summary[summary.Family == 'Sizing']
    hybrid = summary[summary.Family == 'Hybrid']
    matrix = sizing.assign(Duration_h=sizing.Battery_MWh/sizing.Battery_MW).pivot(
        index='Battery_MW', columns='Duration_h', values='NPV_EUR')/1e6
    fig,ax = plt.subplots(figsize=(8,5))
    bound = max(float(np.abs(matrix.values).max()), 1e-6)
    im = ax.imshow(matrix.values, cmap='RdBu', vmin=-bound, vmax=bound, aspect='auto')
    ax.set_xticks(range(len(matrix.columns)), [f'{h:g} h' for h in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), [f'{p:g}' for p in matrix.index])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v=matrix.iloc[i,j]
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>bound*.6 else 'black')
    ax.set(xlabel='Nominal duration',ylabel='Battery power (MW)',title=f'Standalone battery NPV — fixed {STAGE4_GRID_MW:g} MW grid')
    fig.colorbar(im,ax=ax,label='NPV (million EUR)')
    save(fig,'17_sizing_npv_heatmap.png')
    fig,ax = plt.subplots(figsize=(10,5))
    vals=hybrid.NPV_EUR/1e6
    ax.bar(['PV only','BESS only','PV+BESS\nsolar charging','PV+BESS\ngrid charging'],vals)
    ax.axhline(0,color='black',lw=.8)
    ax.set(ylabel='NPV (million EUR)',title=f'Hybrid scenarios — {hybrid.Grid_MW.iloc[0]:g} MW grid')
    save(fig,'18_hybrid_npv_comparison.png')
    fig,ax=plt.subplots(figsize=(10,5))
    for name in hybrid.Project:
        subset=cash_table[cash_table.Project==name]
        ax.plot(subset.Year,subset.Discounted_Cash_Flow_EUR.cumsum()/1e6,label=name)
    ax.axhline(0,color='black',lw=.8)
    ax.set(xlabel='Project year',ylabel='Cumulative discounted cash flow (million EUR)',title='Discounted investment recovery')
    ax.legend(fontsize=8)
    save(fig,'19_discounted_cash_flow.png')
    fig,ax=plt.subplots(figsize=(8,5))
    ax.bar(increments.Comparison,increments.NPV_EUR/1e6)
    ax.axhline(0,color='black',lw=.8)
    ax.set(ylabel='Incremental NPV (million EUR)',title='Economic value of adding storage to PV')
    save(fig,'20_incremental_battery_npv.png')
    focus='D_PV_BESS_grid'
    data=sensitivity[(sensitivity.Project==focus)&np.isclose(sensitivity.Discount_rate,RATE)]
    mat=data.pivot(index='Margin_factor',columns='Equipment_CAPEX_factor',values='NPV_EUR')/1e6
    fig,ax=plt.subplots(figsize=(8,6))
    bound=max(float(np.abs(mat.values).max()),1e-6)
    im=ax.imshow(mat.values,origin='lower',aspect='auto',cmap='RdBu',vmin=-bound,vmax=bound)
    ax.set_xticks(range(len(mat.columns)),[f'{x:.0%}' for x in mat.columns])
    ax.set_yticks(range(len(mat.index)),[f'{x:.0%}' for x in mat.index])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v=mat.iloc[i,j]
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>bound*.6 else 'black')
    ax.set(xlabel='Equipment CAPEX relative to base',ylabel='Future margin relative to 2025',title='Hybrid D: investment sensitivity')
    fig.colorbar(im,ax=ax,label='NPV (million EUR)')
    save(fig,'21_hybrid_npv_sensitivity.png')

# %% 5. EXECUTE — this section runs automatically in Spyder
assert YEARS > 0 and RATE > 0
assert all(0 <= x < 1 for x in [PV_MARGIN_DECLINE,BESS_MARGIN_DECLINE,PV_OM,BESS_OM,GRID_OM])
assert min(PV_EUR_KWP,BESS_EUR_KWH,BESS_EUR_KW,GRID_EUR_KW)>=0
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
projects=load_projects()
print(f'Loaded {len(projects)} projects from Stage 4 and Stage 5.',flush=True)
rows,cash_rows,flows=[],[],{}
for row in projects:
    cash,cost= cashflows(row)
    flows[row['Project']]=cash
    rows.append({**row,**cost,**evaluate(cash)})
    for t,cf in enumerate(cash):
        cash_rows.append({'Project':row['Project'],'Year':t,'Cash_Flow_EUR':cf,
                          'Discounted_Cash_Flow_EUR':cf/(1+RATE)**t})
summary=pd.DataFrame(rows)
cash_table=pd.DataFrame(cash_rows)
# Incremental projects share the PV asset and grid; subtract full cash flows.
increments=[]
for name,label in [('C_PV_BESS_solar','C minus A'),('D_PV_BESS_grid','D minus A')]:
    delta=flows[name]-flows['A_PV_only']
    increments.append({'Comparison':label,'Incremental_CAPEX_EUR':-delta[0],
                       'Incremental_year1_CF_EUR':delta[1],**evaluate(delta)})
# D vs independent PV and BESS: includes saving one grid connection under assumptions.
separate=flows['A_PV_only']+flows['B_BESS_only']
colocation=flows['D_PV_BESS_grid']-separate
increments=pd.DataFrame(increments)
# No-build benchmark avoids selecting an uneconomic project simply because it is least negative.
standalone=summary[summary.Family=='Sizing']
best=standalone.loc[standalone.NPV_EUR.idxmax()]
print('\nBEST OF NINE STANDALONE SIZES (before no-build comparison):')
print(best[['Project','Total_CAPEX_EUR','NPV_EUR','IRR_pct']].to_string())
print('No-build benchmark NPV: EUR 0')
print('Preferred in this screening:',best.Project if best.NPV_EUR>0 else 'No build')
print('\nHYBRID COMPARISON')
print(summary[summary.Family=='Hybrid'][['Project','Total_CAPEX_EUR','NPV_EUR','IRR_pct','Simple_payback_years']].round(2).to_string(index=False))
print('\nINCREMENTAL BATTERY INVESTMENT')
print(increments.round(2).to_string(index=False))
print(f'Co-location NPV difference, D minus (A+B): EUR {npv(colocation,RATE):,.2f}')
# Sensitivity: all 13 projects, 75 combinations each. No optimization re-run.
sens=[]
for row in projects:
    for r in DISCOUNT_RATES:
        for mf in MARGIN_FACTORS:
            for kf in CAPEX_FACTORS:
                cash,_=cashflows(row,kf,mf)
                sens.append({'Project':row['Project'],'Discount_rate':r,'Margin_factor':mf,
                             'Equipment_CAPEX_factor':kf,'NPV_EUR':npv(cash,r)})
sensitivity=pd.DataFrame(sens)
# Validation: independent present-value identities and base-case sensitivity match.
assert np.isclose(npv([-100,110],.1),0,atol=1e-9)
assert np.isclose(irr([-100,110]),.1,atol=1e-9)
assert np.isclose(payback([-100,60,60]),1+40/60)
for row in rows:
    cf=flows[row['Project']]
    assert np.isclose(cf[0],-row['Total_CAPEX_EUR'])
    assert np.isclose(cf[1],row['Annual_Margin_EUR']-row['Annual_fixed_OPEX_EUR'])
    check=sensitivity[(sensitivity.Project==row['Project'])&np.isclose(sensitivity.Discount_rate,RATE)&np.isclose(sensitivity.Margin_factor,1)&np.isclose(sensitivity.Equipment_CAPEX_factor,1)]
    if not check.empty:
        assert len(check)==1 and np.isclose(check.NPV_EUR.iloc[0],row['NPV_EUR'])
assert np.isclose(increments.NPV_EUR.iloc[1],npv(flows['D_PV_BESS_grid'],RATE)-npv(flows['A_PV_only'],RATE))
summary.to_csv(RESULTS/'financial_summary_2025.csv',index=False)
cash_table.to_csv(RESULTS/'annual_cash_flows.csv',index=False)
increments.to_csv(RESULTS/'incremental_battery_economics.csv',index=False)
sensitivity.to_csv(RESULTS/'financial_sensitivity.csv',index=False)
pd.DataFrame([{'Comparison':'D minus (A+B)','NPV_difference_EUR':npv(colocation,RATE)}]).to_csv(RESULTS/'colocation_comparison.csv',index=False)
assumptions=dict(years=YEARS,discount_rate=RATE,pv_eur_kwp=PV_EUR_KWP,bess_eur_kwh=BESS_EUR_KWH,bess_eur_kw=BESS_EUR_KW,grid_eur_kw=GRID_EUR_KW,pv_om=PV_OM,bess_om=BESS_OM,grid_om=GRID_OM,pv_margin_decline=PV_MARGIN_DECLINE,bess_margin_decline=BESS_MARGIN_DECLINE,stage4_grid_mw=STAGE4_GRID_MW,source='Illustrative user-editable assumptions, not vendor quotes',limitations='2025 perfect-foresight hourly margin repeated with proxy declines; no tax, debt, subsidies, replacement, salvage or additional trading/grid variable fees; no dispatch reoptimization')
(RESULTS/'financial_assumptions.json').write_text(json.dumps(assumptions,indent=2),encoding='utf-8')
print('\nValidation tests passed. CSV files saved.',flush=True)
plot_all(summary,cash_table,increments,sensitivity)
print('\nSTAGE 6 COMPLETED SUCCESSFULLY',flush=True)
print('Results:',RESULTS)
print('Figures:',FIGURES)
# END OF COMPLETE STAGE 6 SCRIPT
