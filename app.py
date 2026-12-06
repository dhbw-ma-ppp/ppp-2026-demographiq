from flask import Flask, render_template, request
import pandas as pd
from Model import modelausgeben, otherfeaturepred
import matplotlib
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
 
app = Flask(__name__)
 
stats = pd.read_csv("Data for demographic changes in Germany/processed_demographic_data.csv")
modeldem, modelpop = modelausgeben(stats)
 
 
@app.route("/")
def home():
 
    germany = stats.iloc[-1]
 
    return render_template(
        "index.html",
        year=int(germany["year"]),
        population=f"{int(germany['population']):,}",
        births=f"{int(germany['births']):,}",
        deaths=f"{int(germany['deaths']):,}",
    )
 
 
@app.route("/population")
def population():
 
    prediction = None
    year = None
 
    selected_year = request.args.get("year")
    k = [0, 0, 0]
    if selected_year:
        year = int(selected_year)
        k = otherfeaturepred(stats, year)
        prediction = modelpop.predict(
            pd.DataFrame(
                {
                    "year": [year],
                    "birth_rate_calculated": [k[0]],
                    "death_rate_calculated": [k[1]],
                    "migration_rate": [k[2]],
                }
            )
        )
        historical_years = stats["year"].tolist()
        historical_values = stats["population"].tolist()
        future_years = list(range(2026, year + 1))
        future_values = []
        for y in future_years:
            future_values.append(
                float(
                    modelpop.predict(
                        pd.DataFrame(
                            {
                                "year": [y],
                                "birth_rate_calculated": [k[0]],
                                "death_rate_calculated": [k[1]],
                                "migration_rate": [k[2]],
                            }
                        )
                    )[0]
                )
            )
        os.makedirs("static", exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(
            historical_years, historical_values, color="green", linewidth=3, label="Historical Data"
        )
        ax.plot(
            future_years, future_values, color="red", linewidth=3, linestyle="--", label="Forecast"
        )
        ax.scatter([year], [future_values[-1]], color="red", s=80, zorder=5)
        ax.legend()
        ax.set_title("Population Forecast Germany")
        ax.set_xlabel("Year")
        ax.set_ylabel("Population")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("static/population_forecast.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
 
        return render_template(
            "population.html",
            prediction=int(prediction[0]),
            year=year,
        )
 
    return render_template(
        "population.html",
        prediction=0,
        year=0,
    )
 
 
@app.route("/demographics")
def demographics():
 
    year = request.args.get("year")
 
    young = None
    working = None
    old = None
 
    if year:
        year = int(year)
        k = otherfeaturepred(stats, year)
        pred = modeldem.predict(
            pd.DataFrame(
                {
                    "year": [year],
                    "birth_rate_calculated": [k[0]],
                    "death_rate_calculated": [k[1]],
                    "migration_rate": [k[2]],
                }
            )
        )
        young = round(pred[0][0], 2)
        working = round(pred[0][1], 2)
        old = round(pred[0][2], 2)
 
        os.makedirs("static", exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 6))
        colors = ["#4CAF50", "#2196F3", "#FF9800"]
        ax.pie(
            [young, working, old],
            labels=["Young", "Working", "Senior"],
            colors=colors,
            startangle=90,
            autopct="%1.1f%%",
            # wedgeprops=dict(width=0.4, edgecolor="white")
        )
        # centre = plt.Circle((0, 0), 0.6, fc="white")
        # ax.add_artist(centre)
        ax.text(0, 0, str(year), ha="center", va="center", fontsize=20, fontweight="bold")
        ax.set(aspect="equal")
        plt.savefig("static/demographics.png", bbox_inches="tight", dpi=300)
        plt.close(fig)
 
    return render_template(
        "demographics.html",
        year=year,
        young=young,
        working=working,
        old=old,
    )
 
 
if __name__ == "__main__":
    app.run(debug=True)