from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta

app = Flask(__name__)

# Load trained model and feature list
model = joblib.load("smart_load_model.pkl")
features = joblib.load("model_features.pkl")

# Initialize a realistic load history buffer (24 hours)
load_history = [4000] * 24

@app.route("/", methods=["GET", "POST"])
def home():

    predictions = None
    suggestion = None

    global load_history

    if request.method == "POST":
        # Get user inputs
        prev_load = float(request.form["prev_load"])
        temp = float(request.form["temp"])
        humidity = float(request.form["humidity"])
        rain = float(request.form["rain"])
        holiday = int(request.form.get("holiday", 0))
        festival = int(request.form.get("festival", 0))

        # Update last load in history
        load_history[-1] = prev_load

        predictions = []

        now = datetime.now()

        for i in range(5):
            future_time = now + timedelta(hours=i+1)
            hour = future_time.hour
            dayofweek = future_time.weekday()
            month = future_time.month

            # Lag & rolling features
            lag_1 = load_history[-1]
            lag_24 = load_history[-24] if len(load_history) >= 24 else load_history[0]
            rolling_3 = np.mean(load_history[-3:])
            rolling_24 = np.mean(load_history)

            # Prepare model input
            input_data = pd.DataFrame([[
                hour,
                dayofweek,
                month,
                temp,
                humidity,
                10,  # wind placeholder
                rain,
                holiday,
                0,   # weekly holiday placeholder
                festival,
                34,  # low development placeholder
                33,  # medium
                33,  # high
                lag_1,
                lag_24,
                rolling_3,
                rolling_24
            ]], columns=features)

            # Predict
            pred = model.predict(input_data)[0]

            # Clamp prediction to ±10% of previous hour for stability
            max_allowed = lag_1 * 1.10
            min_allowed = lag_1 * 0.90
            pred = max(min(pred, max_allowed), min_allowed)

            predictions.append(round(pred, 2))

            # Update load history
            load_history.append(pred)
            load_history.pop(0)

        avg_load = np.mean(predictions)

        # Suggestion based on avg load
        if avg_load > 4500:
            suggestion = "🔴 High Load Expected → Activate Backup / Demand Response"
        elif avg_load > 3500:
            suggestion = "🟡 Moderate Load → Shift Non-Critical Loads"
        else:
            suggestion = "🟢 Normal Load → No Action Needed"

    return render_template("index.html", predictions=predictions, suggestion=suggestion)

if __name__ == "__main__":
    app.run(debug=True)