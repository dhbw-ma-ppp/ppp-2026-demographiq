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
            ("ridge", Ridge(alpha=4)),
        ]
    )
    tscv = TimeSeriesSplit(n_splits=5)
    model.fit(x, y)
    b = cross_validate(model, x, y, cv=tscv, scoring=["r2"])
    return model, b
 
 
def dt(data):
    data = data[data["year"] > 1990]
    models = []
    for regressdata in ["birth_rate_calculated", "death_rate_calculated", "migration_rate"]:
        x, y = (data[["year"]], data[regressdata])
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("poly", PolynomialFeatures(degree=1)),
                ("ridge", Ridge(alpha=5)),
            ]
        )
        model.fit(x, y)
        models.append(model)
    return models
 
 
def otherfeaturepred(data, year):
    werte = []
    models = dt(data)
    for i in range(len(models)):
        a = models[i].predict(pd.DataFrame({"year": [year]}))[0]
        werte.append(float(a))
    return werte
 
 
def modelausgeben(data):
    model2, b = population(data, ["young_people_percent", "adults_percent", "old_people_percent"])
    model, b = population(data, "population")
    return model2, model
 
 
if __name__ == "__main__":
    model2, model = modelausgeben(stats)
    print(model.named_steps["ridge"].coef_)
    print(stats.iloc[-1][["birth_rate_calculated", "death_rate_calculated", "migration_rate"]])
    year = 2010
    k = otherfeaturepred(stats, year)
    print(k)
    print(
        model.predict(
            pd.DataFrame(
                {
                    "year": [year],
                    "birth_rate_calculated": k[0],
                    "death_rate_calculated": k[1],
                    "migration_rate": k[2],
                }
            )
        )
    )
    print(
        model2.predict(
            pd.DataFrame(
                {
                    "year": [year],
                    "birth_rate_calculated": k[0],
                    "death_rate_calculated": k[1],
                    "migration_rate": k[2],
                }
            )
        )
    )
 
# data=data[data["year"]>2000]