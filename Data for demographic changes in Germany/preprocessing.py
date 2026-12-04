from pathlib import Path
import csv
import re

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

WORLD_BANK_FILE = (
    BASE_DIR
    / "API_DEU_DS2_en_csv_v2_280648.csv"
)

BIRTHS_FILE = (
    BASE_DIR
    / "12612-0001_de.csv"
)

DEATHS_FILE = (
    BASE_DIR
    / "12613-0001_de.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "processed_demographic_data.csv"
)


INDICATORS = {
    "SP.POP.TOTL": "population",
    "SM.POP.NETM": "net_migration",
    "SP.DYN.TFRT.IN": "fertility_rate",
    "NY.GDP.PCAP.CD": "gdp_per_capita",

    # Altersgruppen in Prozent
    "SP.POP.0014.TO.ZS": "young_people_percent",
    "SP.POP.1564.TO.ZS": "adults_percent",
    "SP.POP.65UP.TO.ZS": "old_people_percent",
}


def load_world_bank(path=WORLD_BANK_FILE):
    raw = pd.read_csv(
        path,
        skiprows=4,
    )

    year_columns = [
        column
        for column in raw.columns
        if str(column).isdigit()
    ]

    selected = raw.loc[
        raw["Indicator Code"].isin(
            INDICATORS.keys()
        ),
        ["Indicator Code"]
        + year_columns,
    ]

    long_df = selected.melt(
        id_vars="Indicator Code",
        var_name="year",
        value_name="value",
    )

    df = (
        long_df
        .pivot(
            index="year",
            columns="Indicator Code",
            values="value",
        )
        .rename(columns=INDICATORS)
        .reset_index()
    )

    df.columns.name = None

    df["year"] = pd.to_numeric(
        df["year"]
    )

    return (
        df
        .sort_values("year")
        .reset_index(drop=True)
    )


def load_destatis(
    path,
    value_index,
    value_name,
):
    rows = []

    with open(
        path,
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.reader(
            file,
            delimiter=";",
        )

        for row in reader:
            if (
                row
                and re.fullmatch(
                    r"\d{4}",
                    row[0].strip(),
                )
            ):
                rows.append({
                    "year": int(row[0]),
                    value_name: int(
                        row[value_index]
                    ),
                })

    return pd.DataFrame(rows)


def build_dataset():
    world_bank = load_world_bank()

    births = load_destatis(
        BIRTHS_FILE,
        5,
        "births",
    )

    deaths = load_destatis(
        DEATHS_FILE,
        1,
        "deaths",
    )

    df = (
        world_bank
        .merge(
            births,
            on="year",
            how="inner",
        )
        .merge(
            deaths,
            on="year",
            how="inner",
        )
    )

    df = (
        df
        .sort_values("year")
        .reset_index(drop=True)
    )

    df["birth_rate_calculated"] = (
        df["births"]
        / df["population"]
        * 1000
    )

    df["death_rate_calculated"] = (
        df["deaths"]
        / df["population"]
        * 1000
    )

    df["natural_growth"] = (
        df["births"]
        - df["deaths"]
    )

    df["demographic_change"] = (
        df["population"].diff()
    )

    df["population_growth_percent"] = (
        df["population"].pct_change()
        * 100
    )

    df["migration_rate"] = (
        df["net_migration"]
        / df["population"]
        * 1000
    )

    # ==========================================
    # Absolute Anzahl Personen pro Altersgruppe
    # ==========================================

    df["young_people_count"] = (
        df["young_people_percent"]
        / 100
        * df["population"]
    )

    df["adults_count"] = (
        df["adults_percent"]
        / 100
        * df["population"]
    )

    df["old_people_count"] = (
        df["old_people_percent"]
        / 100
        * df["population"]
    )

    df["old_young_ratio"] = (
    df["old_people_percent"]
    / df["young_people_percent"]
    )

    df["dependency_ratio"] = (
    (df["young_people_percent"] + df["old_people_percent"])
    / df["adults_percent"]
    )

    df["target_population"] = (
        df["population"]
        .shift(-1)
    )

    integer_columns = [
    "population",
    "births",
    "deaths",
    "young_people_count",
    "adults_count",
    "old_people_count",
    "natural_growth",
    ]

    for col in integer_columns:
        df[col] = df[col].round().astype("Int64")

    df["target_population"] = (
    df["target_population"]
    .round()
    .astype("Int64")
    )

    df = df[
    [
        # Zeit
        "year",

        # Zielvariable
        "target_population",

        # Bevölkerung
        "population",
        "demographic_change",
        "population_growth_percent",

        # Geburten / Sterbefälle
        "births",
        "deaths",
        "natural_growth",
        "birth_rate_calculated",
        "death_rate_calculated",

        # Migration
        "net_migration",
        "migration_rate",

        # Fertilität
        "fertility_rate",

        # Wirtschaft
        "gdp_per_capita",

        # Altersgruppen in %
        "young_people_percent",
        "adults_percent",
        "old_people_percent",

        # Altersgruppen absolut
        "young_people_count",
        "adults_count",
        "old_people_count",

        # Demographische Kennzahlen
        "old_young_ratio",
        "dependency_ratio",
    ]
]
    return df


if __name__ == "__main__":
    df = build_dataset()

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(df.head())