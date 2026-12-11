
import numpy as np
import pandas as pd

from revenue_forecast import (
    generate_revenue_forecast
)

from pricing_engine import (
    PRICE_CHANGES,
    simulate_price,
    recommend_prices,
    summarize_scenario
)


# ==========================================
# STRATEGY DEFINITIONS
# ==========================================

STRATEGIES = {
    -15: "Aggressive Discount",
    -10: "Moderate Discount",
    -5: "Light Discount",
    0: "Baseline",
    5: "Light Increase",
    10: "Moderate Increase",
    15: "Aggressive Increase"
}


# ==========================================
# COMPARE PRICING STRATEGIES
# ==========================================

def compare_scenarios(
    forecast,
    elasticity_multiplier=1.0
):

    records = []

    for change in PRICE_CHANGES:

        scenario = simulate_price(
            forecast,
            change,
            elasticity_multiplier
        )

        summary = summarize_scenario(
            scenario
        )

        records.append({
            "strategy": STRATEGIES[change],
            "price_change_pct": change,
            **summary
        })

    optimized = recommend_prices(
        forecast,
        elasticity_multiplier
    )

    optimized_summary = summarize_scenario(
        optimized
    )

    records.append({
        "strategy": "ORION Dynamic Pricing",
        "price_change_pct": np.nan,
        **optimized_summary
    })

    results = pd.DataFrame(records)

    results["revenue_rank"] = (
        results["revenue"]
        .round(2)
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    return results, optimized


# ==========================================
# APPLY FIXED DAILY PRICING STRATEGY
# ==========================================

def apply_fixed_strategy(
    forecast,
    recommendations,
    elasticity_multiplier
):

    price_map = recommendations.set_index(
        "stay_date"
    )["price_change_pct"]

    changes = forecast["stay_date"].map(
        price_map
    )

    if changes.isna().any():

        raise ValueError(
            "Missing pricing recommendations."
        )

    records = []

    for change in sorted(changes.unique()):

        subset = forecast.loc[
            changes == change
        ].copy()

        scenario = simulate_price(
            subset,
            float(change),
            elasticity_multiplier
        )

        records.append(scenario)

    return pd.concat(
        records,
        ignore_index=True
    ).sort_values(
        "stay_date"
    ).reset_index(drop=True)


# ==========================================
# ELASTICITY SENSITIVITY ANALYSIS
# ==========================================

def sensitivity_analysis(
    forecast,
    recommendations
):

    assumptions = {
        "Low price sensitivity": 0.50,
        "Base price sensitivity": 1.00,
        "High price sensitivity": 1.50
    }

    records = []

    for label, multiplier in assumptions.items():

        scenario = apply_fixed_strategy(
            forecast,
            recommendations,
            multiplier
        )

        summary = summarize_scenario(
            scenario
        )

        records.append({
            "assumption": label,
            "elasticity_multiplier": multiplier,
            **summary
        })

    return pd.DataFrame(records)


# ==========================================
# VALIDATION AND OUTPUT
# ==========================================

if __name__ == "__main__":

    (
        forecast,
        demand_metrics,
        revenue_metrics,
        validation
    ) = generate_revenue_forecast()

    scenarios, optimized = compare_scenarios(
        forecast
    )

    sensitivity = sensitivity_analysis(
        forecast,
        optimized
    )

    baseline = scenarios.loc[
        scenarios["strategy"] == "Baseline"
    ].iloc[0]

    dynamic = scenarios.loc[
        scenarios["strategy"]
        == "ORION Dynamic Pricing"
    ].iloc[0]

    # Validate baseline reconciliation.

    np.testing.assert_allclose(
        baseline["revenue"],
        forecast["forecast_revenue"].sum()
    )

    # Dynamic pricing must match or exceed
    # uniform pricing under the same assumptions.

    assert (
        dynamic["revenue"]
        >= scenarios["revenue"].max() - 0.01
    )

    assert len(scenarios) == 8

    assert len(sensitivity) == 3

    assert scenarios["occupancy"].between(
        0, 100
    ).all()

    assert sensitivity["occupancy"].between(
        0, 100
    ).all()

    # Fixed strategy at base elasticity
    # must reproduce the optimized scenario.

    base_sensitivity = sensitivity.loc[
        sensitivity["elasticity_multiplier"] == 1
    ].iloc[0]

    np.testing.assert_allclose(
        base_sensitivity["revenue"],
        dynamic["revenue"]
    )

    print("=" * 60)
    print("ORION | PRICING STRATEGY COMPARISON")
    print("=" * 60)

    columns = [
        "strategy",
        "occupancy",
        "adr",
        "revpar",
        "revenue",
        "uplift",
        "uplift_pct",
        "revenue_rank"
    ]

    print(
        scenarios[columns]
        .round(2)
        .to_string(index=False)
    )

    print()
    print("=" * 60)
    print("ORION | ELASTICITY SENSITIVITY ANALYSIS")
    print("=" * 60)

    columns = [
        "assumption",
        "elasticity_multiplier",
        "occupancy",
        "revenue",
        "uplift",
        "uplift_pct"
    ]

    print(
        sensitivity[columns]
        .round(2)
        .to_string(index=False)
    )

    print()
    print("=" * 60)
    print("ORION | RECOMMENDED STRATEGY")
    print("=" * 60)

    print(
        f"Baseline revenue: EUR "
        f"{baseline['revenue']:,.2f}"
    )

    print(
        f"Optimized revenue: EUR "
        f"{dynamic['revenue']:,.2f}"
    )

    print(
        f"Potential revenue uplift: EUR "
        f"{dynamic['uplift']:+,.2f}"
    )

    print(
        f"Potential revenue uplift: "
        f"{dynamic['uplift_pct']:+.2f}%"
    )

    print(
        f"Optimized occupancy: "
        f"{dynamic['occupancy']:.2f}%"
    )

    print(
        f"Optimized ADR: EUR "
        f"{dynamic['adr']:.2f}"
    )

    print(
        f"Optimized RevPAR: EUR "
        f"{dynamic['revpar']:.2f}"
    )

    print()
    print("ORION scenario simulator validation passed.")

