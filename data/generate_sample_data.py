"""Generate realistic sample datasets for DataLens AI (Phase 2).

Creates:
- data/sales_data.csv: Order-level sales records across 12 months with
  regional/monthly trends, VIP customers, underperforming products, and
  intentional data anomalies.
- data/regional_targets.csv: Monthly revenue targets by region for multi-file
  actual-vs-target analysis.
"""

from __future__ import annotations

import calendar
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent

REGIONS: Tuple[str, ...] = ("North", "West", "East", "Central", "South")
REGION_WEIGHTS: Dict[str, float] = {
    "North": 0.31,
    "West": 0.24,
    "East": 0.19,
    "Central": 0.15,
    "South": 0.11,
}
REGION_UNIT_MULTIPLIER: Dict[str, float] = {
    "North": 1.30,
    "West": 1.15,
    "East": 1.00,
    "Central": 0.90,
    "South": 0.78,
}

# 12 complete months: 2025-12 through 2026-11
MONTHS: Tuple[Tuple[int, int], ...] = (
    (2025, 12),
    (2026, 1),
    (2026, 2),
    (2026, 3),
    (2026, 4),
    (2026, 5),
    (2026, 6),
    (2026, 7),
    (2026, 8),
    (2026, 9),
    (2026, 10),
    (2026, 11),
)
MONTH_ORDER_COUNTS: Dict[str, int] = {
    "2025-12": 17,
    "2026-01": 13,
    "2026-02": 12,
    "2026-03": 15,
    "2026-04": 16,
    "2026-05": 17,
    "2026-06": 18,
    "2026-07": 15,
    "2026-08": 17,
    "2026-09": 20,
    "2026-10": 22,
    "2026-11": 23,
}
MONTH_WEIGHTS: Dict[str, float] = {
    "2025-12": 1.00,
    "2026-01": 0.85,
    "2026-02": 0.82,
    "2026-03": 0.92,
    "2026-04": 0.96,
    "2026-05": 1.00,
    "2026-06": 1.05,
    "2026-07": 0.94,
    "2026-08": 1.02,
    "2026-09": 1.12,
    "2026-10": 1.20,
    "2026-11": 1.28,
}


@dataclass(frozen=True)
class ProductSpec:
    """Catalog metadata for synthetic order generation."""

    name: str
    category: str
    base_price: float
    demand_weight: float
    unit_range: Tuple[int, int]


PRODUCTS: Tuple[ProductSpec, ...] = (
    # Strong & steady performers
    ProductSpec("PulseBI Suite", "Analytics", 1400.00, 0.16, (2, 16)),
    ProductSpec("CloudSync Enterprise", "Software", 1200.00, 0.15, (2, 14)),
    ProductSpec("EdgeGateway Pro", "Hardware", 1500.00, 0.13, (1, 12)),
    ProductSpec("Enterprise Onboarding", "Services", 2200.00, 0.10, (1, 8)),
    ProductSpec("Managed Support Plan", "Services", 950.00, 0.13, (2, 12)),
    ProductSpec("DataGuard Security", "Software", 850.00, 0.12, (2, 15)),
    ProductSpec("SmartSensor Hub", "Hardware", 420.00, 0.11, (3, 20)),
    # Deliberately underperforming products (low volume, low unit price/units)
    ProductSpec("LegacyConnector Basic", "Software", 180.00, 0.04, (1, 4)),
    ProductSpec("MicroDock Mini", "Hardware", 110.00, 0.03, (1, 5)),
    ProductSpec("ForecastLite Add-on", "Analytics", 240.00, 0.03, (1, 4)),
)

ALL_CUSTOMERS: Tuple[str, ...] = tuple(f"CUST-{idx}" for idx in range(101, 136))
VIP_CUSTOMERS: Tuple[str, ...] = ("CUST-101", "CUST-105", "CUST-112", "CUST-118", "CUST-125")


def _pick_customer(rng: random.Random) -> Tuple[str, float]:
    """Select a customer ID with higher frequency and order size for VIP accounts."""
    if rng.random() < 0.34:
        return rng.choice(VIP_CUSTOMERS), 1.65
    regular_customers = [c for c in ALL_CUSTOMERS if c not in VIP_CUSTOMERS]
    return rng.choice(regular_customers), 1.0


def _pick_order_date(rng: random.Random, year: int, month: int) -> date:
    """Sample a day within the specified year and month."""
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, rng.randint(1, last_day))


def _build_normal_order(rng: random.Random, year: int, month: int) -> Dict[str, object]:
    """Generate a single clean, consistent sales order record."""
    order_dt = _pick_order_date(rng, year, month)
    month_label = f"{year:04d}-{month:02d}"
    region = rng.choices(REGIONS, weights=[REGION_WEIGHTS[r] for r in REGIONS], k=1)[0]
    product = rng.choices(PRODUCTS, weights=[p.demand_weight for p in PRODUCTS], k=1)[0]
    customer_id, customer_mult = _pick_customer(rng)

    low_units, high_units = product.unit_range
    base_units = rng.randint(low_units, high_units)
    scaled_units = max(
        1,
        round(base_units * REGION_UNIT_MULTIPLIER[region] * MONTH_WEIGHTS[month_label] * customer_mult),
    )

    price_jitter = rng.uniform(0.96, 1.04)
    unit_price = round(product.base_price * price_jitter, 2)
    discount_pct = round(rng.choice([0.0, 0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]), 2)
    revenue = round(scaled_units * unit_price * (1.0 - discount_pct), 2)

    return {
        "order_date": order_dt.isoformat(),
        "region": region,
        "category": product.category,
        "product": product.name,
        "customer_id": customer_id,
        "units_sold": scaled_units,
        "unit_price": unit_price,
        "discount_pct": discount_pct,
        "revenue": revenue,
    }


def _build_injected_anomalies() -> Tuple[List[Dict[str, object]], List[Dict[str, str]]]:
    """Define deliberate, varied anomalies for testing anomaly detection."""
    anomaly_specs = [
        (
            {
                "order_date": "2026-09-18",
                "region": "North",
                "category": "Analytics",
                "product": "PulseBI Suite",
                "customer_id": "CUST-101",
                "units_sold": 180,
                "unit_price": 1400.00,
                "discount_pct": 0.05,
                "revenue": 239400.00,
            },
            "Massive revenue & units spike (180 units, $239,400.00 vs typical ~$5k-$20k orders)",
        ),
        (
            {
                "order_date": "2026-03-14",
                "region": "South",
                "category": "Hardware",
                "product": "EdgeGateway Pro",
                "customer_id": "CUST-119",
                "units_sold": -4,
                "unit_price": 1500.00,
                "discount_pct": 0.00,
                "revenue": -6000.00,
            },
            "Negative units_sold (-4) and negative revenue (-$6,000.00)",
        ),
        (
            {
                "order_date": "2026-05-22",
                "region": "East",
                "category": "Services",
                "product": "Managed Support Plan",
                "customer_id": "CUST-127",
                "units_sold": 0,
                "unit_price": 950.00,
                "discount_pct": 0.00,
                "revenue": 2850.00,
            },
            "Zero units_sold (0) paired with non-zero revenue ($2,850.00)",
        ),
        (
            {
                "order_date": "2026-07-09",
                "region": "Central",
                "category": "Software",
                "product": "CloudSync Enterprise",
                "customer_id": "CUST-108",
                "units_sold": 12,
                "unit_price": 1200.00,
                "discount_pct": 0.85,
                "revenue": 2160.00,
            },
            "Unusually high discount_pct (0.85 / 85%, normal range 0%-25%)",
        ),
        (
            {
                "order_date": "2026-10-21",
                "region": "West",
                "category": "Services",
                "product": "Enterprise Onboarding",
                "customer_id": "CUST-105",
                "units_sold": 5,
                "unit_price": 2200.00,
                "discount_pct": 0.10,
                "revenue": 49500.00,
            },
            "Revenue mismatch (recorded $49,500.00 vs expected $9,900.00 from 5 * $2,200 * 0.90)",
        ),
    ]

    records = [spec[0] for spec in anomaly_specs]
    descriptions = [
        {
            "order_date": str(spec[0]["order_date"]),
            "region": str(spec[0]["region"]),
            "product": str(spec[0]["product"]),
            "reason": spec[1],
        }
        for spec in anomaly_specs
    ]
    return records, descriptions


def generate_sales_data(rng: random.Random) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """Build the complete sales DataFrame sorted by order_date with sequential order IDs."""
    normal_records: List[Dict[str, object]] = []
    for year, month in MONTHS:
        month_label = f"{year:04d}-{month:02d}"
        for _ in range(MONTH_ORDER_COUNTS[month_label]):
            normal_records.append(_build_normal_order(rng, year, month))
    anomaly_records, anomaly_descriptions = _build_injected_anomalies()

    # Tag anomaly records temporarily so we can report their assigned order_id after sorting
    for idx, rec in enumerate(anomaly_records):
        rec["_anomaly_idx"] = idx

    all_records = normal_records + anomaly_records
    all_records.sort(key=lambda r: str(r["order_date"]))

    rows: List[Dict[str, object]] = []
    for seq, rec in enumerate(all_records, start=1001):
        order_id = f"ORD-{seq}"
        anomaly_idx = rec.pop("_anomaly_idx", None)
        if anomaly_idx is not None:
            anomaly_descriptions[int(anomaly_idx)]["order_id"] = order_id

        rows.append(
            {
                "order_id": order_id,
                "order_date": rec["order_date"],
                "region": rec["region"],
                "category": rec["category"],
                "product": rec["product"],
                "customer_id": rec["customer_id"],
                "units_sold": rec["units_sold"],
                "unit_price": rec["unit_price"],
                "discount_pct": rec["discount_pct"],
                "revenue": rec["revenue"],
            }
        )

    columns = [
        "order_id",
        "order_date",
        "region",
        "category",
        "product",
        "customer_id",
        "units_sold",
        "unit_price",
        "discount_pct",
        "revenue",
    ]
    return pd.DataFrame(rows, columns=columns), anomaly_descriptions


def generate_regional_targets(sales_df: pd.DataFrame, rng: random.Random) -> pd.DataFrame:
    """Build monthly regional revenue targets calibrated for realistic actual-vs-target variance."""
    df = sales_df.copy()
    df["month"] = df["order_date"].str.slice(0, 7)

    # Compute baseline monthly average per region (excluding the extreme $239.4k outlier)
    clean_df = df[df["revenue"].between(0, 50000)]
    regional_monthly_avg = (
        clean_df.groupby(["region", "month"])["revenue"].sum().groupby("region").mean().to_dict()
    )

    # Regional attainment biases so some regions consistently beat/trail targets
    region_target_factor = {
        "North": 0.90,
        "West": 0.96,
        "East": 1.02,
        "Central": 1.08,
        "South": 1.15,
    }

    target_rows: List[Dict[str, object]] = []
    for year, month in MONTHS:
        month_str = f"{year:04d}-{month:02d}"
        seasonality = MONTH_WEIGHTS[month_str]
        for region in REGIONS:
            base_avg = regional_monthly_avg.get(region, 25000.0)
            noise = rng.uniform(0.93, 1.07)
            raw_target = base_avg * seasonality * region_target_factor[region] * noise
            target_revenue = round(raw_target / 100.0) * 100.0
            target_rows.append(
                {
                    "region": region,
                    "month": month_str,
                    "target_revenue": float(round(target_revenue, 2)),
                }
            )

    return pd.DataFrame(target_rows, columns=["region", "month", "target_revenue"])


def main() -> None:
    """Generate sample CSV files and print a verification summary."""
    rng = random.Random(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sales_df, anomaly_descriptions = generate_sales_data(rng)
    targets_df = generate_regional_targets(sales_df, rng)

    sales_path = OUTPUT_DIR / "sales_data.csv"
    targets_path = OUTPUT_DIR / "regional_targets.csv"

    sales_df.to_csv(sales_path, index=False)
    targets_df.to_csv(targets_path, index=False)

    print("=== Generated Sample Datasets ===")
    print(f"1. {sales_path} -> {len(sales_df)} rows | date range: {sales_df['order_date'].min()} to {sales_df['order_date'].max()}")
    print(f"2. {targets_path} -> {len(targets_df)} rows | month range: {targets_df['month'].min()} to {targets_df['month'].max()}")

    print("\n=== Revenue by Region ===")
    region_summary = (
        sales_df.groupby("region", as_index=False)["revenue"]
        .agg(orders="count", total_revenue="sum")
        .sort_values("total_revenue", ascending=False)
    )
    print(region_summary.to_string(index=False))

    print("\n=== Top 5 Customers ===")
    top_customers = (
        sales_df.groupby("customer_id", as_index=False)["revenue"]
        .agg(orders="count", total_revenue="sum")
        .sort_values("total_revenue", ascending=False)
        .head(5)
    )
    print(top_customers.to_string(index=False))

    print("\n=== Bottom 3 Products (Underperforming) ===")
    bottom_products = (
        sales_df.groupby("product", as_index=False)["revenue"]
        .agg(orders="count", total_revenue="sum")
        .sort_values("total_revenue", ascending=True)
        .head(3)
    )
    print(bottom_products.to_string(index=False))

    print("\n=== Injected Anomalies ===")
    for item in anomaly_descriptions:
        print(f"- {item['order_id']} ({item['order_date']}, {item['region']}, {item['product']}): {item['reason']}")


if __name__ == "__main__":
    main()
