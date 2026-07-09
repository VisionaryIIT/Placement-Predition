# app.py

import os
from pathlib import Path

from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env if it exists
env_path = BASE_DIR / ".env"
if env_path.exists():
    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip()
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError as exc:
    raise RuntimeError(f"Model file not found at {MODEL_PATH}") from exc


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        int_features = [
            float(request.form['IQ']),
            float(request.form['CGPA']),
            float(request.form['10th_Marks']),
            float(request.form['12th_Marks']),
            float(request.form['Communication_Skills'])
        ]
    except (KeyError, ValueError):
        return render_template('index.html', prediction_text='Please enter valid numeric values.')

    feature_names = ['IQ', 'CGPA', '10th_Marks', '12th_Marks', 'Communication_Skills']
    final_features = pd.DataFrame([int_features], columns=feature_names)

    prediction = model.predict(final_features)
    output = 'Placed' if int(prediction[0]) == 1 else 'Not Placed'

    return render_template('index.html', prediction_text='Prediction: {}'.format(output))


if __name__ == "__main__":
    flask_host = os.environ.get("FLASK_HOST", "0.0.0.0")
    flask_port = int(os.environ.get("FLASK_PORT", 5000))
    flask_debug = os.environ.get("FLASK_DEBUG", "True").lower() in ("true", "1", "yes")
    app.run(debug=flask_debug, host=flask_host, port=flask_port)
