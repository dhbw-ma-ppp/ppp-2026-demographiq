import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent)
)

import pandas as pd
import pytest

from preprocessing import (
    build_dataset,
    load_destatis,
    load_world_bank,
)


# ==================================================
# WORLD BANK
# ==================================================

def test_world_bank_contains_expected_columns():
    data = load_world_bank()

    expected = {
        "year",
        "population",
        "net_migration",
        "fertility_rate",
        "gdp_per_capita",
        "age_0_14",
        "age_15_64",
        "age_65_plus",
    }

    assert expected.issubset(set(data.columns))


def test_world_bank_year_range():
    data = load_world_bank()

    assert data["year"].min() == 1960
    assert data["year"].max() == 2025


# ==================================================
# DESTATIS GEBURTEN
# ==================================================

def test_births_2000():
    births = load_destatis(
        "12612-0001_de.csv",
        5,
        "births",
    )

    row = births.loc[
        births["year"] == 2000
    ].iloc[0]

    assert row["births"] == 766999


def test_births_2025():
    births = load_destatis(
        "12612-0001_de.csv",
        5,
        "births",
    )

    row = births.loc[
        births["year"] == 2025
    ].iloc[0]

    assert row["births"] == 654241


# ==================================================
# DESTATIS STERBEFÄLLE
# ==================================================

def test_deaths_2000():
    deaths = load_destatis(
        "12613-0001_de.csv",
        1,
        "deaths",
    )

    row = deaths.loc[
        deaths["year"] == 2000
    ].iloc[0]

    assert row["deaths"] == 838797


def test_deaths_2020():
    deaths = load_destatis(
        "12613-0001_de.csv",
        1,
        "deaths",
    )

    row = deaths.loc[
        deaths["year"] == 2020
    ].iloc[0]

    assert row["deaths"] == 985572


# ==================================================
# MERGE
# ==================================================

def test_all_years_present_after_merge():
    data = build_dataset()

    assert set(data["year"]) == set(
        range(1960, 2026)
    )


def test_merge_keeps_births_and_deaths():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    assert row["births"] == 766999
    assert row["deaths"] == 838797


def test_dataset_has_expected_length():
    data = build_dataset()

    assert len(data) == 66


# ==================================================
# CALCULATED VALUES
# ==================================================

def test_natural_growth_2000():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    expected = 766999 - 838797

    assert row["natural_growth"] == expected


def test_birth_rate_2000():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    expected = (
        766999
        / row["population"]
        * 1000
    )

    assert row[
        "birth_rate_calculated"
    ] == pytest.approx(expected)


def test_death_rate_2000():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    expected = (
        838797
        / row["population"]
        * 1000
    )

    assert row[
        "death_rate_calculated"
    ] == pytest.approx(expected)


def test_population_change_2001():
    data = (
        build_dataset()
        .set_index("year")
    )

    expected = (
        data.loc[2001, "population"]
        - data.loc[2000, "population"]
    )

    assert (
        data.loc[
            2001,
            "demographic_change",
        ]
        == expected
    )


def test_target_population_2000():
    data = (
        build_dataset()
        .set_index("year")
    )

    assert (
        data.loc[
            2000,
            "target_population",
        ]
        == data.loc[
            2001,
            "population",
        ]
    )


def test_last_target_population_is_nan():
    data = (
        build_dataset()
        .set_index("year")
    )

    assert pd.isna(
        data.loc[
            2025,
            "target_population",
        ]
    )


# ==================================================
# AGE DISTRIBUTION
# ==================================================

def test_age_distribution_sums_to_100():
    data = build_dataset()

    row = (
        data
        .set_index("year")
        .loc[2020]
    )

    total = (
        row["age_0_14"]
        + row["age_15_64"]
        + row["age_65_plus"]
    )

    assert total == pytest.approx(
        100,
        abs=0.5
    )


# ==================================================
# RANDOM REFERENCE YEAR
# ==================================================

def test_reference_year_2015():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2015]
    )

    assert row["births"] == 737575
    assert row["deaths"] == 925200


# ==================================================
# DATA CONSISTENCY
# ==================================================

def test_years_are_sorted():
    data = build_dataset()

    years = data["year"].tolist()

    assert years == sorted(years)


def test_no_duplicate_years():
    data = build_dataset()

    assert data["year"].is_unique

def test_births_and_deaths_match_source_data_2000():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    assert row["births"] == 766999
    assert row["deaths"] == 838797
    assert row["natural_growth"] == -71798