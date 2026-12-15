"""Checks using supplied summary outputs (not hourly solver verification)."""
from pathlib import Path
import unittest
import json
import math
import csv

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

def rows(name):
    with (R/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

class SummaryTests(unittest.TestCase):
    def test_syntax(self):
        paths = sorted((ROOT/"scripts").glob("*.py"))
        self.assertEqual(len(paths), 8)
        for p in paths + [ROOT/"run_all.py"]:
            compile(p.read_text(encoding="utf-8-sig"), str(p), "exec")
    def test_energy_and_margin(self):
        a = {x["Indicator"]:float(x["Value"]) for x in rows("annual_battery_summary_2025.csv")}
        m = a["Annual arbitrage margin (EUR)"]
        self.assertAlmostEqual(a["Energy sold (MWh)"], .9*a["Energy purchased (MWh)"], places=6)
        self.assertAlmostEqual(a["Sales revenue (EUR)"]-a["Purchase cost (EUR)"], m, places=5)
        s = rows("battery_sizing_2025.csv")
        self.assertEqual(len(s), 9)
        b = next(x for x in s if float(x["Power_MW"])==5 and float(x["Capacity_MWh"])==10)
        h = next(x for x in rows("hybrid_scenario_comparison_2025.csv") if x["Scenario"]=="B_BESS_only")
        for x in (b,h,rows("rolling_strategy_comparison_2025.csv")[0]):
            self.assertAlmostEqual(float(x["Annual_Margin_EUR"]),m,places=5)
    def test_hybrid_balance(self):
        for x in rows("hybrid_scenario_comparison_2025.csv"):
            f=lambda k:float(x[k])
            self.assertAlmostEqual(f("PV_available_MWh"), f("PV_generated_MWh")+f("PV_curtailed_MWh"), places=5)
            self.assertAlmostEqual(f("PV_generated_MWh")+f("Import_MWh"),f("Export_MWh")+f("Battery_losses_MWh"),places=5)
            self.assertAlmostEqual(f("Sales_Revenue_EUR")-f("Purchase_Cost_EUR"),f("Annual_Margin_EUR"),places=5)
    def test_npv(self):
        rate=json.loads((R/"financial_assumptions.json").read_text())["discount_rate"]
        cf=rows("annual_cash_flows.csv")
        for x in rows("financial_summary_2025.csv"):
            total=sum(float(y["Cash_Flow_EUR"])/(1+rate)**int(y["Year"]) for y in cf if y["Project"]==x["Project"])
            self.assertAlmostEqual(total,float(x["NPV_EUR"]),places=5)
    def test_ageing_cashflow(self):
        cf=rows("battery_lifetime_cashflows.csv")
        for x in rows("degradation_base_case.csv"):
            last=max((y for y in cf if y["Strategy"]==x["Strategy"]),key=lambda y:int(y["Year"]))
            self.assertAlmostEqual(float(last["Cumulative_discounted_CF_EUR"]),float(x["NPV_with_ageing_EUR"]),places=5)
    def test_risk(self):
        for x in rows("monte_carlo_risk_summary.csv"):
            self.assertEqual(int(x["Draws"]),10000)
            self.assertTrue(0<=float(x["Probability_negative_NPV_pct"])<=100)
            self.assertLessEqual(float(x["P05_NPV_EUR"]),float(x["Median_NPV_EUR"]))
            self.assertLessEqual(float(x["Median_NPV_EUR"]),float(x["P95_NPV_EUR"]))
