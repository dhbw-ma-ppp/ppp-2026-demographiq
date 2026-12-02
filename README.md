# DemographiQ – Demographic Forecasting for Germany

<!-- Fill in every section by the milestone (Thu Dec 10). The plan (what, which data, who does
     what) should be here by Fri Dec 4. Delete these comments when you're done. -->

## What it does

<!-- Two or three sentences: who would use it, and what for. A screenshot helps. -->
DemographiQ is a data-driven web application that analyzes demographic developments in Germany and predicts future population trends using machine learning.

The project combines historical demographic data, data preprocessing, and a Decision Tree model to forecast population changes. The results are presented through a web-based interface with visualizations and statistical insights.

## How to start it

```
uv sync
<the command that starts your app>
```

Run the tests with `uv run pytest`.

## The data

<!-- Where it comes from (link), its licence, how big it is, and how to get it if it's not in
     the repository (large files don't belong in git: add a download script instead). -->
The project uses demographic data about Germany to analyze historical population developments and generate future predictions.

The planned dataset includes the following indicators:

- **Total population:** Historical population figures in Germany.
- **Birth rates:** Number of births over a given period.
- **Death rates:** Number of deaths over a given period.
- **Fertility rates:** Average number of children per woman.
- **Age distribution:** Population structure across different age groups.
- **Demographic changes:** Long-term population growth, decline, and structural changes.

The data will be collected, cleaned, and preprocessed by the Data Team before being provided to the Model Team.

The exact data sources, dataset size, and licensing information will be added once they have been determined.

### What the data reflects, and what it doesn't

<!-- Who collected it, and why? What's missing (years, regions, people, values)? What can your
     app NOT tell you? If there is a model: how good is it, compared with which baseline? -->
The dataset is intended to represent historical demographic developments in Germany and provide a foundation for predicting future population trends.

The analysis focuses on identifying patterns and changes in population size and demographic indicators over time.

However, demographic developments are influenced by many factors, including:

- Migration and immigration
- Economic conditions
- Political decisions
- Social changes
- Birth and death rates

The model cannot account for every possible external influence. Therefore, its predictions should be interpreted as estimates based on historical patterns rather than guaranteed future outcomes.

The model will be evaluated to assess its prediction performance, accuracy, and limitations.

## Team

| Member | GitHub | Main work packages |
|---|---|---|
| Mika Güven | [@mikagueven](https://github.com/mikagueven) | |
| Nils Grill | [@Nils2809](https://github.com/Nils2809) | |
| Yusuf Emre Karagöz | [@Yusuf-Emre-dot](https://github.com/Yusuf-Emre-dot) | |

The work packages are on the Project board of this repository. How we work: see
[WORKFLOW.md](WORKFLOW.md).
