from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import pandas as pd

stats = pd.read_csv("Data for demographic changes in Germany/processed_demographic_data.csv")


def population(data, regressdata):
    x, y = (
        data[["year", "birth_rate_calculated", "death_rate_calculated", "migration_rate"]],
        data[regressdata],
    )
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=1)),
            ("ridge", Ridge(alpha=1)),
        ]
    )
    tscv = TimeSeriesSplit(n_splits=5)
    model.fit(x, y)
    b = cross_validate(model, x, y, cv=tscv, scoring=["r2"])
    return model, b


def modelausgeben(data):
    model2, b = population(data, ["young_people_percent", "adults_percent", "old_people_percent"])
    model, b = population(data, "population")
    return model2, model


if __name__ == "__main__":
    model2, model = modelausgeben(stats)
    print(model.named_steps["ridge"].coef_)
