# twin.py - Digital twin: 3 what-if scenarios
PROD_RATE = 100        # units per hour at full load
HOURS = 24
REPAIR_HR = 8          # machine fail ho to repair ka time (assumption)
COST_FAILURE = 50000   # ek failure ka cost (assumption)
COST_STOP_HR = 1500    # ek ghanta band rakhne ka cost (assumption)
COST_DOWNTIME_HR = 2000

SCENARIOS = {
    "Continue operation":        {"load": 1.0, "stop_hours": 0, "risk_factor": 1.0},
    "Stop for maintenance (4h)": {"load": 0.0, "stop_hours": 4, "risk_factor": 0.1},
    "Reduce load to 70%":        {"load": 0.7, "stop_hours": 0, "risk_factor": 0.5},
}

def simulate(p_fail):
    rows = []
    for name, s in SCENARIOS.items():
        risk = min(1.0, p_fail * s["risk_factor"])
        produced = PROD_RATE * (HOURS - s["stop_hours"]) * s["load"]
        downtime = s["stop_hours"] + risk * REPAIR_HR
        cost = (risk * COST_FAILURE
                + s["stop_hours"] * COST_STOP_HR
                + risk * REPAIR_HR * COST_DOWNTIME_HR)
        rows.append({"scenario": name, "risk": round(risk, 3),
                     "units_produced": round(produced),
                     "expected_downtime_hr": round(downtime, 1),
                     "expected_cost": round(cost)})
    best = min(rows, key=lambda r: r["expected_cost"])
    return rows, best["scenario"]