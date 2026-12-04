from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import pandas as pd

dummy_data = pd.DataFrame(
    {
        "year": [
            2000,
            2001,
            2002,
            2003,
            2004,
            2005,
            2006,
            2007,
            2008,
            2009,
            2010,
            2011,
            2012,
            2013,
            2014,
            2015,
            2016,
            2017,
            2018,
            2019,
            2020,
            2021,
            2022,
            2023,
            2024,
        ],
        "population": [
            82.2,
            82.4,
            82.5,
            82.6,
            82.5,
            82.4,
            82.3,
            82.2,
            82.1,
            81.9,
            81.8,
            80.3,
            80.5,
            80.8,
            81.2,
            81.5,
            81.8,
            82.1,
            82.4,
            82.7,
            83.0,
            83.1,
            83.2,
            83.3,
            83.4,
        ],
    }
)


dummy_demographic = pd.DataFrame(
    {
        "year": [2000, 2002, 2004, 2006, 2008, 2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024],
        "young": [23.0, 22.7, 22.4, 22.0, 21.7, 21.3, 20.9, 20.5, 20.1, 19.8, 19.4, 19.0, 18.6],
        "adult": [61.0, 60.8, 60.6, 60.5, 60.2, 60.0, 59.8, 59.5, 59.3, 59.0, 58.7, 58.4, 58.1],
        "old": [16.0, 16.5, 17.0, 17.5, 18.1, 18.7, 19.3, 20.0, 20.6, 21.2, 21.9, 22.6, 23.3],
    }
)


def population(data, regressdata):
    x, y = data[["year"]], data[regressdata]
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=3)),
            ("ridge", Ridge(alpha=1.0)),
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
    model2, model = modelausgeben(dummy_demographic, dummy_data)
    print(model.predict(pd.DataFrame({"year": [2030]})))

    # print("R²:", b["test_r2"].mean())

    print(model2.predict(pd.DataFrame({"year": [2030]})))
