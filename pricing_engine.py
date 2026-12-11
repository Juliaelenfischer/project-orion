
import numpy as np
import pandas as pd

from revenue_forecast import (
    generate_revenue_forecast
)


# ==========================================
# PRICING CONFIGURATION
# ==========================================

PRICE_CHANGES = [
    -15, -10, -5, 0, 5, 10, 15
]


# ==========================================
# PRICE ELASTICITY
# ==========================================

def estimate_elasticity(occupancy):

    return np.select(
        [
            occupancy < 60,
            occupancy < 80
        ],
        [
            1.60,
            0.95
        ],
        default=0.65
    )


# ==========================================
# SIMULATE PRICE STRATEGY
# ==========================================

def simulate_price(
    forecast,
    price_change_pct,
    elasticity_multiplier=1.0
):

    if not -15 <= price_change_pct <= 15:
        raise ValueError(
            "Price change must be between -15% and +15%."
        )

    if elasticity_multiplier <= 0:
        raise ValueError(
            "Elasticity multiplier must be positive."
        )

    df = forecast.copy()

    df["price_change_pct"] = price_change_pct

    df["elasticity"] = (
        estimate_elasticity(
            df["forecast_occupancy"]
        )
        * elasticity_multiplier
    )

    price_factor = (
        1 + price_change_pct / 100
    )

    # Only future bookings receive new prices.

    df["scenario_new_adr"] = (
        df["estimated_new_adr"]
        * price_factor
    )

    # Constant elasticity demand response.

    demand_factor = (
        price_factor ** (-df["elasticity"])
    )

    potential_new_rooms = (
        df["expected_new_rooms"]
        * demand_factor
    )

    available_inventory = (
        df["capacity"]
        - df["expected_retained_rooms"]
    ).clip(lower=0)

    df["scenario_new_rooms"] = np.minimum(
        potential_new_rooms,
        available_inventory
    )

    # Existing retained bookings remain unchanged.

    df["scenario_rooms"] = (
        df["expected_retained_rooms"]
        + df["scenario_new_rooms"]
    )

    df["scenario_occupancy"] = (
        df["scenario_rooms"]
        / df["capacity"]
        * 100
    )

    df["scenario_new_revenue"] = (
        df["scenario_new_rooms"]
        * df["scenario_new_adr"]
    )

    df["scenario_revenue"] = (
        df["retained_revenue"]
        + df["scenario_new_revenue"]
    )

    df["scenario_adr"] = (
        df["scenario_revenue"]
        / df["scenario_rooms"].replace(
            0, float("nan")
        )
    ).fillna(0)

    df["scenario_revpar"] = (
        df["scenario_revenue"]
        / df["capacity"]
    )

    df["revenue_uplift"] = (
        df["scenario_revenue"]
        - df["forecast_revenue"]
    )

    df["revenue_uplift_pct"] = (
        df["revenue_uplift"]
        / df["forecast_revenue"].replace(
            0, float("nan")
        )
        * 100
    ).fillna(0)

    return df


# ==========================================
# DYNAMIC PRICING OPTIMIZATION
# ==========================================

def recommend_prices(
    forecast,
    elasticity_multiplier=1.0
):

    scenarios = []

    for change in PRICE_CHANGES:

        scenario = simulate_price(
            forecast,
            change,
            elasticity_multiplier
        )

        scenarios.append(scenario)

    candidates = pd.concat(
        scenarios,
        ignore_index=True
    )

    # Prefer smaller price changes when
    # projected revenues are equal to the cent.

    candidates["absolute_change"] = (
        candidates["price_change_pct"].abs()
    )

    candidates["objective"] = (
        candidates["scenario_revenue"].round(2)
    )

    best = candidates.sort_values(
        [
            "stay_date",
            "objective",
            "absolute_change"
        ],
        ascending=[
            True,
            False,
            True
        ]
    ).drop_duplicates(
        subset="stay_date",
        keep="first"
    )

    best = best.sort_values(
        "stay_date"
    ).reset_index(drop=True)

    # Keep baseline if rounding produces
    # a negligible negative revenue uplift.

    best = best.drop(
        columns=[
            "absolute_change",
            "objective"
        ]
    )

    baseline = simulate_price(
        forecast,
        0,
        elasticity_multiplier
    ).sort_values(
        "stay_date"
    ).reset_index(drop=True)

    negative = best["revenue_uplift"] < 0

    best.loc[negative, baseline.columns] = (
        baseline.loc[negative, baseline.columns]
    )

    best["pricing_action"] = np.select(
        [
            best["price_change_pct"] > 0,
            best["price_change_pct"] < 0
        ],
        [
            "Increase",
            "Decrease"
        ],
        default="Maintain"
    )

    return best


# ==========================================
# SCENARIO SUMMARY
# ==========================================

def summarize_scenario(df):

    capacity = df["capacity"].sum()

    rooms = df["scenario_rooms"].sum()

    revenue = df["scenario_revenue"].sum()

    baseline = df["forecast_revenue"].sum()

    uplift = revenue - baseline

    return {
        "rooms": rooms,
        "occupancy": rooms / capacity * 100,
        "revenue": revenue,
        "adr": revenue / rooms if rooms else 0,
        "revpar": revenue / capacity,
        "uplift": uplift,
        "uplift_pct": (
            uplift / baseline * 100
            if baseline else 0
        )
    }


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

    baseline = simulate_price(
        forecast,
        0
    )

    optimized = recommend_prices(
        forecast
    )

    # A 0% price change must reproduce
    # the original revenue forecast.

    np.testing.assert_allclose(
        baseline["scenario_revenue"],
        forecast["forecast_revenue"]
    )

    np.testing.assert_allclose(
        baseline["scenario_rooms"],
        forecast["forecast_rooms"]
    )

    # Validate inventory and retained revenue.

    for change in PRICE_CHANGES:

        scenario = simulate_price(
            forecast,
            change
        )

        assert (
            scenario["scenario_rooms"]
            <= scenario["capacity"] + 1e-8
        ).all()

        assert (
            scenario["scenario_rooms"] >= 0
        ).all()

        np.testing.assert_allclose(
            scenario["retained_revenue"],
            forecast["retained_revenue"]
        )

    assert len(optimized) == 90

    assert (
        optimized["revenue_uplift"] >= -1e-8
    ).all()

    assert optimized[
        "price_change_pct"
    ].isin(PRICE_CHANGES).all()

    summary = summarize_scenario(
        optimized
    )

    print("=" * 50)
    print("ORION | DYNAMIC PRICING ENGINE")
    print("=" * 50)

    print(
        f"Baseline revenue: EUR "
        f"{forecast['forecast_revenue'].sum():,.2f}"
    )

    print(
        f"Optimized revenue: EUR "
        f"{summary['revenue']:,.2f}"
    )

    print(
        f"Potential revenue uplift: EUR "
        f"{summary['uplift']:+,.2f}"
    )

    print(
        f"Potential revenue uplift: "
        f"{summary['uplift_pct']:+.2f}%"
    )

    print(
        f"Optimized occupancy: "
        f"{summary['occupancy']:.2f}%"
    )

    print(
        f"Optimized ADR: EUR "
        f"{summary['adr']:.2f}"
    )

    print(
        f"Optimized RevPAR: EUR "
        f"{summary['revpar']:.2f}"
    )

    print()
    print("=" * 50)
    print("PRICING ACTIONS")
    print("=" * 50)

    for action in [
        "Increase",
        "Maintain",
        "Decrease"
    ]:

        days = (
            optimized["pricing_action"] == action
        ).sum()

        print(f"{action}: {days} days")

    print()
    print("=" * 50)
    print("FIRST 10 PRICING RECOMMENDATIONS")
    print("=" * 50)

    columns = [
        "stay_date",
        "estimated_new_adr",
        "scenario_new_adr",
        "price_change_pct",
        "pricing_action",
        "revenue_uplift"
    ]

    table = optimized[columns].head(10).copy()

    numeric_columns = table.select_dtypes(
        include="number"
    ).columns

    table[numeric_columns] = (
        table[numeric_columns].round(2)
    )

    print(
        table.to_string(index=False)
    )

    print()
    print("ORION pricing engine validation passed.")

