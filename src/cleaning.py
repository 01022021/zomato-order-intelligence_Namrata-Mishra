
import pandas as pd
import logging
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)

AUDIT_FILE = Path("reports/partA_data_audit.md")

MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]


def record_audit(stage, df, audit_records):
    missing_counts = df[MISSING_COLUMNS].isna().sum().to_dict()

    audit_records.append({
        "Cleaning Stage": stage,
        "Rows": len(df),
        **missing_counts
    })

    logger.info("%s: %d rows", stage, len(df))


def clean_orders(df):
    df = df.copy()
    audit_records = []

    logger.info("Starting data cleaning...")

    # Stage 1: Original dataset
    record_audit("Before cleaning", df, audit_records)

    # Stage 2: Remove duplicates
    df = df.drop_duplicates(keep="first")
    record_audit("After duplicate removal", df, audit_records)

    # Stage 3: Standardise strings
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})

    df["weather"] = df["weather"].str.strip()
    df["weather"] = df["weather"].replace("NA", pd.NA)

    record_audit("After string standardisation", df, audit_records)

    # Stage 4: Convert data types
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"],
        errors="coerce"
    )

    timestamp_text = df["order_ts"].astype("string")

    timestamp_1 = pd.to_datetime(
        timestamp_text,
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    timestamp_2 = pd.to_datetime(
        timestamp_text,
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    df["order_ts"] = timestamp_1.fillna(timestamp_2)

    record_audit("After data type conversion", df, audit_records)

    # Stage 5: Remove invalid orders
    df = df[df["items"] != 0].copy()

    df = df[
        df["distance_km"].isna() |
        (df["distance_km"] >= 0)
    ].copy()

    record_audit("After invalid order removal", df, audit_records)

    # Stage 6: Create audit table
    audit_table = pd.DataFrame(audit_records)

    audit_markdown = (
        "\n## 8. Cleaning Stage Audit Log\n\n"
        "Row counts and missing values recorded after each cleaning stage.\n\n"
        + audit_table.to_markdown(index=False)
        + "\n"
    )

    # Stage 7: Update audit report without duplicate sections
        # Stage 7: Update audit report while preserving later sections
    AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)

    if AUDIT_FILE.exists():
        existing_report = AUDIT_FILE.read_text(encoding="utf-8")
    else:
        existing_report = ""

    marker = "\n## 8. Cleaning Stage Audit Log"
    preserved_sections = ""

    if marker in existing_report:
        before, rest = existing_report.split(marker, 1)

        # Preserve sections after Section 8
        next_section_pos = rest.find("\n## ")

        if next_section_pos != -1:
            preserved_sections = rest[next_section_pos:]

        existing_report = before.rstrip()

    with AUDIT_FILE.open("w", encoding="utf-8") as file:
        file.write(
            existing_report
            + audit_markdown
            + preserved_sections
            + "\n"
        )

    logger.info("Audit report updated: %s", AUDIT_FILE)

    return df