## What it does

DemographiQ is a web application that analyzes demographic developments in Germany and predicts future population trends.

Users can enter a year up to 2065 and receive a forecast of Germany's population. The application visualizes the predicted population development and the expected age distribution using interactive charts.

---

## How to start it

```bash
uv sync
uv run python app.py
```

Run the tests with:

```bash
uv run pytest
```

---

## The data

The project combines demographic and economic data for Germany from official sources.

### Sources

- World Bank Open Data
  - Total population
  - Net migration
  - Fertility rate
  - GDP per capita
  - Population shares of age groups

- Destatis (Federal Statistical Office of Germany)
  - Births
  - Deaths

### Features

The processed dataset contains:

- Population
- Births and deaths
- Birth and death rates
- Net migration
- Fertility rate
- GDP per capita
- Young people (0–14 years)
- Adults (15–64 years)
- Older people (65+ years)
- Demographic indicators such as dependency ratio and old-young ratio

---

## The model

The application uses a machine learning pipeline consisting of:

- StandardScaler
- Polynomial Features (degree 1)
- Ridge Regression

Time-series cross-validation is performed using `TimeSeriesSplit`.

The model predicts:

- Total population
- Share of young people (0–14)
- Share of adults (15–64)
- Share of older people (65+)

for future years up to 2065.

---

## What the data reflects, and what it doesn't

The dataset reflects demographic developments in Germany between 1960 and 2025.

It captures trends in population growth, aging, fertility, migration, and mortality. However, future developments are influenced by factors that are difficult to predict, such as political decisions, migration policies, economic crises, pandemics, and other unexpected events.

Therefore, the forecasts should be interpreted as projections based on historical trends rather than exact predictions.

---

## Team

| Member             | GitHub                                               | Main work packages                       |
| ------------------ | ---------------------------------------------------- | ---------------------------------------- |
| Mika Güven         | [@mikagueven](https://github.com/mikagueven)         | HTML Templates, Web Application          |
| Nils Grill         | [@Nils2809](https://github.com/Nils2809)             | Data acquisition, preprocessing, testing |
| Yusuf Emre Karagöz | [@Yusuf-Emre-dot](https://github.com/Yusuf-Emre-dot) | ML Model                                 |

The work packages are managed through the project board of this repository.

See [WORKFLOW.md](WORKFLOW.md) for the development workflow.
