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
    "young_people_percent",
    "adults_percent",
    "old_people_percent",
    }

    assert expected.issubset(data.columns)


def test_world_bank_year_range():
    data = load_world_bank()

    assert data["year"].min() == 1960
    assert data["year"].max() == 2025


# ==================================================
# DESTATIS BIRTHS
# ==================================================

def test_births_2000():
    data = load_destatis(
        "12612-0001_de.csv",
        5,
        "births",
    )

    assert (
        data.loc[data["year"] == 2000, "births"]
        .iloc[0]
        == 766999
    )


def test_births_2025():
    data = load_destatis(
        "12612-0001_de.csv",
        5,
        "births",
    )

    assert (
        data.loc[data["year"] == 2025, "births"]
        .iloc[0]
        == 654241
    )


# ==================================================
# DESTATIS DEATHS
# ==================================================

def test_deaths_2000():
    data = load_destatis(
        "12613-0001_de.csv",
        1,
        "deaths",
    )

    assert (
        data.loc[data["year"] == 2000, "deaths"]
        .iloc[0]
        == 838797
    )


def test_deaths_2020():
    data = load_destatis(
        "12613-0001_de.csv",
        1,
        "deaths",
    )

    assert (
        data.loc[data["year"] == 2020, "deaths"]
        .iloc[0]
        == 985572
    )


# ==================================================
# MERGE
# ==================================================

def test_dataset_contains_all_years():
    data = build_dataset()

    assert set(data["year"]) == set(
        range(1960, 2026)
    )


def test_dataset_length():
    data = build_dataset()

    assert len(data) == 66


def test_births_and_deaths_are_merged_correctly():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    assert row["births"] == 766999
    assert row["deaths"] == 838797


# ==================================================
# CALCULATED VALUES
# ==================================================

def test_natural_growth_2000():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    assert row["natural_growth"] == -71798


def test_birth_rate_2000():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    expected = (
        row["births"]
        / row["population"]
        * 1000
    )

    assert row["birth_rate_calculated"] == pytest.approx(
        expected
    )


def test_death_rate_2000():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2000]
    )

    expected = (
        row["deaths"]
        / row["population"]
        * 1000
    )

    assert row["death_rate_calculated"] == pytest.approx(
        expected
    )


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
        data.loc[2001, "demographic_change"]
        == expected
    )


def test_target_population_2000():
    data = (
        build_dataset()
        .set_index("year")
    )

    assert (
        data.loc[2000, "target_population"]
        == data.loc[2001, "population"]
    )


def test_target_population_last_year():
    data = (
        build_dataset()
        .set_index("year")
    )

    assert pd.isna(
        data.loc[2025, "target_population"]
    )


# ==================================================
# AGE GROUPS
# ==================================================

def test_age_groups_sum_to_100_percent():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2020]
    )

    total = (
    row["young_people_percent"]
    + row["adults_percent"]
    + row["old_people_percent"]
    )

    assert total == pytest.approx(
        100,
        abs=0.5
    )


def test_young_people_count_formula():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2020]
    )

    expected = round(
        row["young_people_percent"]
        / 100
        * row["population"]
    )

    assert row["young_people_count"] == expected


def test_adults_count_formula():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2020]
    )

    expected = round(
        row["adults_percent"]
        / 100
        * row["population"]
    )

    assert row["adults_count"] == expected


def test_old_people_count_formula():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2020]
    )

    expected = round(
        row["old_people_percent"]
        / 100
        * row["population"]
    )

    assert row["old_people_count"] == expected


# ==================================================
# RATIOS
# ==================================================

def test_old_young_ratio_formula():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2020]
    )

    expected = (
        row["old_people_percent"]
        / row["young_people_percent"]
    )

    assert row["old_young_ratio"] == pytest.approx(
        expected
    )


def test_dependency_ratio_formula():
    row = (
        build_dataset()
        .set_index("year")
        .loc[2020]
    )

    expected = (
        (
            row["young_people_percent"]
            + row["old_people_percent"]
        )
        / row["adults_percent"]
    )

    assert row["dependency_ratio"] == pytest.approx(
        expected
    )


# ==================================================
# REFERENCE YEAR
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
    years = (
        build_dataset()["year"]
        .tolist()
    )

    assert years == sorted(years)


def test_no_duplicate_years():
    data = build_dataset()

    assert data["year"].is_unique