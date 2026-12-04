from flask import Flask, render_template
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
    return render_template("population.html")


@app.route("/demographics")
def demographics():
    return render_template("demographics.html")


if __name__ == "__main__":
    app.run(debug=True)
