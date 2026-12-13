"""Regenerate the bundled demo datasets (deterministic; see sample_data/README.md for provenance)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris

OUT = Path(__file__).resolve().parent


def synthetic_churn(n: int = 1000, seed: int = 7) -> pd.DataFrame:
    """SYNTHETIC customer-churn data with deliberately injected data-quality problems."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    monthly = np.round(rng.normal(65, 20, n).clip(15, 130), 2)
    calls = rng.poisson(1.5, n)
    gender = rng.choice(["Male", "Female"], n)
    logit = -1.0 + 0.9 * (contract == "Month-to-month") - 0.04 * tenure + 0.35 * calls + 0.01 * (monthly - 65)
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    start = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D")
    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n)],
            "gender": gender,
            "signup_date": start.strftime("%d/%m/%Y"),
            "tenure_months": tenure.astype(float),
            "contract": contract,
            "monthly_charges": [f"${v:,.2f}" for v in monthly],
            "support_calls": calls.astype(float),
            "region": rng.choice(["North", "South", "East", "West"], n),
            "churn_reason_code": np.where(
                churn == 1, "R" + pd.Series(rng.integers(1, 4, n)).astype(str), "NONE"
            ),
            "churn": churn,
        }
    )
    # Injected problems (documented in README.md)
    idx = rng.choice(n, 60, replace=False)
    df.loc[idx[:30], "tenure_months"] = np.nan
    df.loc[idx[30:45], "support_calls"] = -999
    df.loc[idx[45:60], "region"] = "unknown"
    v = rng.choice(n, 40, replace=False)
    df.loc[v[:15], "gender"] = "male "
    df.loc[v[15:25], "gender"] = "FEMALE"
    df.loc[v[25:40], "contract"] = "month-to-month"
    out = rng.choice(n, 8, replace=False)
    df.loc[out, "tenure_months"] = 600.0
    dups = df.sample(25, random_state=seed)
    return pd.concat([df, dups], ignore_index=True)


def synthetic_house_prices(n: int = 800, seed: int = 11) -> pd.DataFrame:
    """SYNTHETIC house-price data (regression demo)."""
    rng = np.random.default_rng(seed)
    area = rng.normal(1500, 450, n).clip(400, 4000).round()
    rooms = (area / 450 + rng.normal(0, 0.8, n)).clip(1, 9).round()
    age = rng.integers(0, 60, n)
    city = rng.choice(["Lahore", "Karachi", "Islamabad", "Multan"], n, p=[0.35, 0.35, 0.2, 0.1])
    city_effect = (
        pd.Series(city).map({"Lahore": 1.0, "Karachi": 1.1, "Islamabad": 1.3, "Multan": 0.8}).to_numpy()
    )
    price = (area * 9000 * city_effect - age * 25000 + rooms * 150000 + rng.normal(0, 900000, n)).clip(
        1_500_000
    )
    df = pd.DataFrame(
        {"area_sqft": area, "rooms": rooms, "age_years": age, "city": city, "price_pkr": price.round(-3)}
    )
    df.loc[rng.choice(n, 25, replace=False), "age_years"] = np.nan
    return df


def main() -> None:
    iris = load_iris(as_frame=True).frame
    iris["species"] = iris.pop("target").map(dict(enumerate(load_iris().target_names)))
    iris.to_csv(OUT / "iris.csv", index=False)
    bc = load_breast_cancer(as_frame=True).frame
    bc.to_csv(OUT / "breast_cancer.csv", index=False)
    load_diabetes(as_frame=True, scaled=False).frame.rename(columns={"target": "progression"}).to_csv(
        OUT / "diabetes.csv", index=False
    )
    synthetic_churn().to_csv(OUT / "synthetic_churn_messy.csv", index=False)
    synthetic_house_prices().to_csv(OUT / "synthetic_house_prices.csv", index=False)


if __name__ == "__main__":
    main()
