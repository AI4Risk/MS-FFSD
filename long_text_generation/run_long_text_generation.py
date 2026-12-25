#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Module 4: rule-based merchant profiles for LLM text generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from initialization.merchant_initialization import BEHAVIOR_HIERARCHY

WORK_DIR = REPO_ROOT / "work"
DEFAULT_SOURCE_INPUT = WORK_DIR / "source_optimized.csv"
DEFAULT_TARGET_INPUT = WORK_DIR / "target_final.csv"
DEFAULT_TRANSACTION_INPUT = WORK_DIR / "transaction_optimized.csv"
DEFAULT_TARGET_BASIC_JSON_OUTPUT = WORK_DIR / "target_basic_profile.jsonl"

# A transaction outside the user's province is classified as online only when
# its merchant category has one of these explicit online/digital semantics.
ONLINE_SEMANTIC_KEYWORDS = (
    "online", "internet", "software", "gaming", "data services", "information search",
    "live streaming", "social networking", "telecom payment", "digital",
)

CONSUMPTION_CATEGORY_BY_BEHAVIOR_LEVEL1 = {
    level1: category
    for level1, category in {
        "Food, Tobacco and Liquor Retail": "Food, Tobacco and Liquor", "Food and Beverage Services": "Food, Tobacco and Liquor", "Apparel and General Shopping": "Clothing and Footwear",
        "Housing Payments and Home Improvement Services": "Housing", "Household and Personal Goods Retail": "Household Equipment, Furnishings and Services",
        "Local Lifestyle and Self-Service Sharing": "Household Equipment, Furnishings and Services", "Local Commuting and On-Demand Travel": "Transport and Communications",
        "Long-Distance Travel Transport": "Transport and Communications", "Vehicle Energy and Automotive Services": "Transport and Communications",
        "Telecommunications, Logistics and Digital Infrastructure Services": "Transport and Communications", "Education Payments and Training Services": "Education, Culture and Recreation",
        "Offline Culture, Sports and Entertainment": "Education, Culture and Recreation", "Online Entertainment and Hobby Spending": "Education, Culture and Recreation",
        "Hotels, Scenic Attractions and Tourism Services": "Education, Culture and Recreation", "Pharmaceutical, Medical Device and Health Retail": "Health Care and Medical Services",
        "General Clinical Care and Health Management": "Health Care and Medical Services", "Specialized Consumer Medical and Care Services": "Health Care and Medical Services",
        "High-Value Goods and Professional Services": "Miscellaneous Goods and Services",
    }.items()
}


def fine_grained_candidates(behavior_level1: str, behavior_level2: str) -> List[str]:
    for level1_map in BEHAVIOR_HIERARCHY.values():
        level2_map = level1_map.get(behavior_level1)
        if level2_map and behavior_level2 in level2_map:
            return list(level2_map[behavior_level2])
    return [behavior_level2]


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(col).replace("\ufeff", "").strip() for col in df.columns]
    return df


def read_csv(path: Path) -> pd.DataFrame:
    return clean_columns(pd.read_csv(path))


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes"})


def top_distribution(series: pd.Series, limit: int = 3) -> str:
    values = series.dropna().astype(str)
    values = values[~values.isin(["", "nan", "None"])]
    if values.empty:
        return "No valid observations"
    names = values.value_counts().head(limit).index.tolist()
    return "; ".join(str(name) for name in names)


def label_amount(mean: float, low: float, high: float) -> str:
    if mean <= low:
        return "low amount"
    if mean >= high:
        return "high amount"
    return "medium amount"


def label_volatility(cv: float) -> str:
    return "stable amount" if cv <= 0.50 else "variable amount"


def label_frequency(count: int, date_count: int) -> str:
    daily_average = count / max(date_count, 1)
    if daily_average >= 1:
        return "high daily frequency"
    if count >= 4:
        return "high weekly frequency"
    return "low frequency"


def label_intraday(group: pd.DataFrame) -> str:
    shares = group["period_tag"].astype(str).value_counts(normalize=True)
    def share(*names: str) -> float:
        return float(sum(shares.get(name, 0.0) for name in names))

    patterns = {
        "concentrated around commuting periods": share("commute_morning", "commute_evening"),
        "concentrated around lunch and evening": share("lunch", "night"),
        "concentrated at night": share("night", "late_night"),
        "concentrated on workday daytime": share("workday_morning", "afternoon"),
    }
    best_name, best_share = max(patterns.items(), key=lambda item: item[1])
    if best_share >= 0.35:
        return best_name
    if not shares.empty and float(shares.iloc[0]) <= 0.35:
        return "distributed across daily periods"
    return "no clear intraday pattern"


def label_week(group: pd.DataFrame) -> str:
    weekend_ratio = as_bool(group["is_weekend"]).mean()
    if weekend_ratio >= 0.40:
        return "weekend-oriented"
    if weekend_ratio <= 0.20:
        return "weekday-oriented"
    return "balanced across the week"


def label_month(group: pd.DataFrame) -> str:
    start_ratio = as_bool(group["is_month_start"]).mean()
    end_ratio = as_bool(group["is_month_end"]).mean()
    bill_ratio = as_bool(group["is_common_bill_day"]).mean()
    labels: List[str] = []
    if start_ratio >= 0.18:
        labels.append("early-month pattern")
    if end_ratio >= 0.18:
        labels.append("late-month pattern")
    if bill_ratio >= 0.18 and not labels:
        labels.append("monthly-cycle pattern")
    return "; ".join(labels) if labels else "weak monthly pattern"


def enrich_transactions(source_df: pd.DataFrame, target_df: pd.DataFrame, txn_df: pd.DataFrame) -> pd.DataFrame:
    txn = txn_df.copy()
    target_columns = ["Target", "behavior_level1", "behavior_level2"]
    txn = txn.merge(target_df[target_columns], on="Target", how="left")
    txn = txn.merge(source_df[["Source", "province"]], on="Source", how="left")
    category_text = (
        txn["behavior_level1"].fillna("").astype(str)
        + " "
        + txn["behavior_level2"].fillna("").astype(str)
    ).str.casefold()
    txn["online_semantic"] = category_text.apply(
        lambda text: any(keyword.casefold() in text for keyword in ONLINE_SEMANTIC_KEYWORDS)
    )
    txn["out_province"] = as_bool(txn["is_out_province_transaction"])
    txn["online_tendency_transaction"] = txn["out_province"] & txn["online_semantic"]
    txn["remote_tendency_transaction"] = txn["out_province"] & ~txn["online_semantic"]
    txn["Amount"] = pd.to_numeric(txn["Amount"], errors="coerce").fillna(0.0)
    return txn


def transaction_stats(group: pd.DataFrame, amount_low: float, amount_high: float) -> Dict[str, object]:
    amount_mean = float(group["Amount"].mean())
    amount_std = float(group["Amount"].std(ddof=0))
    amount_cv = amount_std / amount_mean if amount_mean > 0 else 0.0
    return {
        "transaction_count": int(len(group)),
        "avg_amount": round(amount_mean, 2),
        "amount_cv": round(amount_cv, 4),
        "amount_preference": label_amount(amount_mean, amount_low, amount_high),
        "amount_volatility": label_volatility(amount_cv),
        "frequency_label": label_frequency(len(group), group["date"].nunique()),
        "intraday_pattern": label_intraday(group),
        "week_pattern": label_week(group),
        "month_pattern": label_month(group),
        "online_tendency_ratio": float(group["online_tendency_transaction"].mean()),
        "remote_tendency_ratio": float(group["remote_tendency_transaction"].mean()),
    }


def tendency_text(online_ratio: float, remote_ratio: float) -> str:
    if online_ratio >= 0.20 and online_ratio >= remote_ratio:
        return "online-oriented"
    if remote_ratio >= 0.20:
        return "remote-oriented"
    return "primarily local and offline"


def print_profile_progress(entity_name: str, current: int, total: int) -> None:
    step = max(total // 20, 1)
    if current == 1 or current == total or current % step == 0:
        print(f"[{entity_name}] {current}/{total}", flush=True)


def build_merchant_profiles(target_df: pd.DataFrame, source_df: pd.DataFrame, txn: pd.DataFrame) -> pd.DataFrame:
    amount_low, amount_high = txn["Amount"].quantile([0.33, 0.67]).tolist()
    source_attributes = source_df.set_index("Source")
    rows: List[Dict[str, object]] = []
    merchant_rows = target_df.to_dict(orient="records")
    print(f"Building merchant base profiles for {len(merchant_rows)} merchants...", flush=True)
    groups = {key: group for key, group in txn.groupby("Target", sort=False)}
    for index, merchant in enumerate(merchant_rows, start=1):
        target_id = merchant["Target"]
        group = groups.get(target_id, txn.iloc[0:0])
        behavior_level1 = str(merchant.get("behavior_level1", "Unknown"))
        behavior_level2 = str(merchant.get("behavior_level2", "Unknown"))
        consumption_category = CONSUMPTION_CATEGORY_BY_BEHAVIOR_LEVEL1.get(
            behavior_level1, "Miscellaneous Goods and Services"
        )
        candidates = fine_grained_candidates(behavior_level1, behavior_level2)
        if group.empty:
            stats = {"transaction_count": 0, "amount_preference": "No transactions", "amount_volatility": "No transactions", "frequency_label": "low frequency", "intraday_pattern": "No transactions", "week_pattern": "No transactions", "month_pattern": "No transactions", "online_tendency_ratio": 0.0, "remote_tendency_ratio": 0.0, "avg_amount": 0.0, "amount_cv": 0.0}
            customer = {key: "No valid observations" for key in ["typical_gender", "typical_age_group", "typical_education", "typical_occupation"]}
        else:
            stats = transaction_stats(group, amount_low, amount_high)
            linked_sources = source_attributes.reindex(group["Source"].unique())
            customer = {
                "typical_gender": top_distribution(linked_sources["gender"], limit=1),
                "typical_age_group": top_distribution(linked_sources["age_group"], limit=1),
                "typical_education": top_distribution(linked_sources["education"], limit=1),
                "typical_occupation": top_distribution(linked_sources["occupation_industry"]),
            }
        profile = (
            f"Consumption category: {consumption_category}; MCC level 1: {behavior_level1}; MCC level 2: {behavior_level2}; "
            f"Amount pattern: {stats['amount_preference']} and {stats['amount_volatility']}; "
            f"Transaction frequency: {stats['frequency_label']}; intraday pattern: {stats['intraday_pattern']}; "
            f"weekly pattern: {stats['week_pattern']}; monthly pattern: {stats['month_pattern']}; "
            f"channel tendency: {tendency_text(float(stats['online_tendency_ratio']), float(stats['remote_tendency_ratio']))}."
        )
        profile_json = json.dumps(
            {
                "Target_id": target_id,
                "merchant_category": {
                    "Consumption_category": consumption_category,
                    "MCC_level1": behavior_level1,
                    "MCC_level2": behavior_level2,
                    "fine_grained_candidates": candidates,
                },
                "transaction_profile": {
                    "amount_level": stats["amount_preference"],
                    "amount_volatility": stats["amount_volatility"],
                    "transaction_frequency": stats["frequency_label"],
                    "intraday_pattern": stats["intraday_pattern"],
                    "weekly_pattern": stats["week_pattern"],
                    "monthly_pattern": stats["month_pattern"],
                    "channel_tendency": tendency_text(float(stats["online_tendency_ratio"]), float(stats["remote_tendency_ratio"])),
                },
                "associated_user_profile": {
                    "dominant_gender": customer["typical_gender"],
                    "dominant_age_group": customer["typical_age_group"],
                    "dominant_education": customer["typical_education"],
                    "occupation_top3": customer["typical_occupation"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        rows.append({**merchant, **stats, **customer, "consumption_category": consumption_category, "basic_profile": profile, "basic_profile_json": profile_json})
        print_profile_progress("merchants", index, len(merchant_rows))
    return pd.DataFrame(rows)


def write_jsonl(path: Path, records: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate merchant profile JSONL for downstream text generation.")
    parser.add_argument("--source-input", type=Path, default=DEFAULT_SOURCE_INPUT)
    parser.add_argument("--target-input", type=Path, default=DEFAULT_TARGET_INPUT)
    parser.add_argument("--transaction-input", type=Path, default=DEFAULT_TRANSACTION_INPUT)
    parser.add_argument("--target-basic-json-output", type=Path, default=DEFAULT_TARGET_BASIC_JSON_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Loading source, final target, and optimized transaction tables...", flush=True)
    source_df, target_df, txn_df = read_csv(args.source_input), read_csv(args.target_input), read_csv(args.transaction_input)
    print(f"Loaded {len(source_df)} users, {len(target_df)} merchants, and {len(txn_df)} transactions.", flush=True)
    print("Joining user, merchant, and transaction attributes...", flush=True)
    txn = enrich_transactions(source_df, target_df, txn_df)
    merchant_profiles = build_merchant_profiles(target_df, source_df, txn)
    print("Writing merchant base-profile JSONL...", flush=True)
    write_jsonl(
        args.target_basic_json_output,
        [
            json.loads(row["basic_profile_json"])
            for row in merchant_profiles[["basic_profile_json"]].to_dict(orient="records")
        ],
    )
    print(f"Merchant base profiles written: {args.target_basic_json_output}", flush=True)


if __name__ == "__main__":
    main()
