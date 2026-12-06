import pandas as pd
import pytest

from Model import (
    population,
    modelausgeben,
    otherfeaturepred,
    stats,
)


# ==================================================
# FEATURE PREDICTIONS
# ==================================================

def test_birth_rate_prediction_reasonable():
    """
    Die vorhergesagte Geburtenrate für 2030
    sollte in einem realistischen Bereich liegen.
    """

    birth_rate = otherfeaturepred(
        stats,
        2030,
    )[0]

    assert 5 <= birth_rate <= 15


def test_death_rate_prediction_reasonable():
    """
    Die vorhergesagte Sterberate für 2030
    sollte in einem realistischen Bereich liegen.
    """

    death_rate = otherfeaturepred(
        stats,
        2030,
    )[1]

    assert 5 <= death_rate <= 20


def test_migration_rate_prediction_reasonable():
    """
    Die Migrationsrate sollte nicht komplett
    unrealistisch werden.
    """

    migration_rate = otherfeaturepred(
        stats,
        2030,
    )[2]

    assert -20 <= migration_rate <= 20


# ==================================================
# POPULATION FORECAST
# ==================================================

def test_population_prediction_2030_reasonable():
    """
    Deutschlands Bevölkerung sollte 2030
    noch in einem plausiblen Bereich liegen.
    """

    _, pop_model = modelausgeben(stats)

    features = otherfeaturepred(
        stats,
        2030,
    )

    prediction = pop_model.predict(
        pd.DataFrame(
            {
                "year": [2030],
                "birth_rate_calculated": [features[0]],
                "death_rate_calculated": [features[1]],
                "migration_rate": [features[2]],
            }
        )
    )[0]

    assert 70000000 <= prediction <= 90000000


def test_population_prediction_2065_reasonable():
    """
    Auch langfristige Bevölkerungsprognosen
    sollten nicht explodieren.
    """

    _, pop_model = modelausgeben(stats)

    features = otherfeaturepred(
        stats,
        2065,
    )

    prediction = pop_model.predict(
        pd.DataFrame(
            {
                "year": [2065],
                "birth_rate_calculated": [features[0]],
                "death_rate_calculated": [features[1]],
                "migration_rate": [features[2]],
            }
        )
    )[0]

    assert 50000000 <= prediction <= 100000000


# ==================================================
# DEMOGRAPHIC STRUCTURE
# ==================================================

def test_age_groups_sum_to_approximately_100():
    """
    Die drei Altersgruppen sollen zusammen
    ungefähr 100 % ergeben.
    """

    demo_model, _ = modelausgeben(stats)

    features = otherfeaturepred(
        stats,
        2030,
    )

    prediction = demo_model.predict(
        pd.DataFrame(
            {
                "year": [2030],
                "birth_rate_calculated": [features[0]],
                "death_rate_calculated": [features[1]],
                "migration_rate": [features[2]],
            }
        )
    )[0]

    total = sum(prediction)

    assert total == pytest.approx(
        100,
        abs=1
    )


def test_old_share_greater_than_young_share_in_2065():
    """
    Deutschland altert.
    Für 2065 sollte der Anteil älterer Menschen
    größer sein als der Anteil junger Menschen.
    """

    demo_model, _ = modelausgeben(stats)

    features = otherfeaturepred(
        stats,
        2065,
    )

    prediction = demo_model.predict(
        pd.DataFrame(
            {
                "year": [2065],
                "birth_rate_calculated": [features[0]],
                "death_rate_calculated": [features[1]],
                "migration_rate": [features[2]],
            }
        )
    )[0]

    young = prediction[0]
    old = prediction[2]

    assert old > young

# ==================================================
# MODEL TRAINING
# ==================================================

def test_cross_validation_returns_five_scores():
    """
    TimeSeriesSplit wurde mit n_splits=5 definiert.
    """

    _, scores = population(
        stats,
        "population",
    )

    assert len(scores["test_r2"]) == 5


def test_cross_validation_has_no_missing_scores():
    """
    Die Cross Validation darf keine NaN-Werte liefern.
    """

    _, scores = population(
        stats,
        "population",
    )

    assert pd.Series(
        scores["test_r2"]
    ).notna().all()