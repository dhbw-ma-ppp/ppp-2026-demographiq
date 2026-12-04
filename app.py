from flask import Flask, render_template, request
import pandas as pd

app = Flask(__name__)

stats = pd.read_csv("data/germany_stats.csv")


@app.route("/")
def home():

    germany = stats.iloc[0]

    return render_template(
        "index.html",
        year=germany["year"],
        population=f"{germany['population']:,}",
        births=f"{germany['births']:,}",
        deaths=f"{germany['deaths']:,}",
    )


@app.route("/population")
def population():

    prediction = None
    year = None

    selected_year = request.args.get("year")

    if selected_year:

        year = int(selected_year)

        prediction = round(
            84.1 - ((year - 2025) * 0.1),
            1,
        )

    return render_template(
        "population.html",
        prediction=prediction,
        year=year,
    )


@app.route("/demographics")
def demographics():

    year = request.args.get("year")

    young = None
    working = None
    old = None

    if year:

        year = int(year)

        young = max(10, round(18 - ((year - 2025) * 0.2), 1))
        working = max(40, round(57 - ((year - 2025) * 0.1), 1))
        old = round(100 - young - working, 1)

    return render_template(
        "demographics.html",
        year=year,
        young=young,
        working=working,
        old=old,
    )


if __name__ == "__main__":
    app.run(debug=True)