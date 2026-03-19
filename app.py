import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
import joblib
from flask import Flask, request, render_template_string

# -------------------- MODEL TRAINING --------------------
raw_train = pd.read_csv("train.csv")
train = pd.read_csv("encoded_train.csv")
test = pd.read_csv("encoded_test.csv")

train = train.drop(columns=["Unnamed: 0"])
test = test.drop(columns=["Unnamed: 0"])

# Convert target to INR
train["price"] = train["price"] * 83
y = train["price"]

categorical_cols = ["brand", "model", "fuel_type", "engine",
                    "transmission", "ext_col", "int_col",
                    "accident", "clean_title"]

encoders = {}
for col in categorical_cols:
    if col in raw_train.columns:
        le = LabelEncoder()
        raw_train[col] = le.fit_transform(raw_train[col].astype(str))
        encoders[col] = le

X = train.drop(columns=["price"])
X = X.select_dtypes(include=["int64", "float64"])

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

val_preds = model.predict(X_val)
print("Validation RMSE (INR):", np.sqrt(mean_squared_error(y_val, val_preds)))
print("Validation R²:", r2_score(y_val, val_preds))

joblib.dump(model, "car_price_model_inr.pkl")
joblib.dump(encoders, "encoders.pkl")

# -------------------- FLASK APP --------------------
app = Flask(__name__)
model = joblib.load("car_price_model_inr.pkl")
encoders = joblib.load("encoders.pkl")

form_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Car Price Predictor</title>
    <link href="https://fonts.googleapis.com/css2?family=Anton&family=Oswald:wght@400;700&display=swap" rel="stylesheet">
    <style>
        body {
            font-family: 'Oswald', sans-serif;
            margin: 0;
            padding: 0;
            background: url('https://img.freepik.com/free-vector/realistic-metal-background-with-different-shapes_23-2148306187.jpg') no-repeat center center fixed;
            background-size: cover;
            color: #333;
        }
        .page-container {
            max-width: 1200px;
            margin: 40px auto;
            padding: 30px;
            background: rgba(245, 245, 245, 0.9);
            border: 4px solid #8b0000;
            border-radius: 10px;
            box-shadow: 0 0 15px rgba(0,0,0,0.5);
        }
        h1 {
            font-family: 'Anton', sans-serif;
            text-align: center;
            margin-bottom: 30px;
            font-size: 2.5em;
            text-transform: uppercase;
            letter-spacing: 2px;
            background: #8b0000;
            padding: 10px;
            border-radius: 5px;
            color: #f5f5f5;
        }
        .form-container {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 20px;
        }
        .form-group {
            min-width: 220px;
            background: #d3d3d3;
            padding: 10px;
            border-radius: 5px;
            border: 2px solid #333;
            box-shadow: inset 0 0 5px rgba(0,0,0,0.2);
        }
        .form-group label {
            display: block;
            margin-bottom: 5px;
            color: #8b0000;
            font-weight: 700;
            font-size: 1.1em;
            text-transform: uppercase;
        }
        .form-group input {
            width: 100%;
            padding: 8px;
            background: #f5f5f5;
            border: 1px solid #1e3a8a;
            border-radius: 5px;
            color: #333;
            font-size: 1em;
            box-shadow: inset 0 0 3px rgba(0,0,0,0.1);
        }
        button {
            background: linear-gradient(45deg, #1e3a8a, #8b0000);
            color: #f5f5f5;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            margin: 30px auto;
            display: block;
            font-family: 'Anton', sans-serif;
            font-size: 1.3em;
            text-transform: uppercase;
            box-shadow: 0 0 10px rgba(0,0,0,0.3);
        }
        button:hover {
            background: linear-gradient(45deg, #8b0000, #1e3a8a);
            box-shadow: 0 0 15px rgba(139,0,0,0.5);
        }
        h2 {
            text-align: center;
            margin-top: 30px;
            color: #1e3a8a;
            font-family: 'Anton', sans-serif;
            background: #f5f5f5;
            padding: 15px;
            border-radius: 5px;
            box-shadow: 0 0 5px rgba(0,0,0,0.2);
            font-size: 1.8em;
        }
        table {
            width: 80%;
            margin: 20px auto;
            border-collapse: collapse;
            font-size: 1em;
        }
        table th, table td {
            border: 2px solid #8b0000;
            padding: 10px;
            text-align: center;
        }
        table th {
            background: #1e3a8a;
            color: #fff;
            text-transform: uppercase;
        }
        table td {
            background: #f5f5f5;
        }
    </style>
</head>
<body>
    <div class="page-container">
        <h1>Car Price Predictor</h1>
        <form method="POST">
            <div class="form-container">
                <div class="form-group"><label>Brand</label><input type="text" name="brand" required></div>
                <div class="form-group"><label>Model</label><input type="text" name="model" required></div>
                <div class="form-group"><label>Model Year</label><input type="number" name="model_year" required></div>
                <div class="form-group"><label>Mileage (km)</label><input type="number" step="0.1" name="milage" required></div>
                <div class="form-group"><label>Fuel Type</label><input type="text" name="fuel_type" required></div>
                <div class="form-group"><label>Engine</label><input type="text" name="engine" required></div>
                <div class="form-group"><label>Transmission</label><input type="text" name="transmission" required></div>
                <div class="form-group"><label>Exterior Color</label><input type="text" name="ext_col" required></div>
                <div class="form-group"><label>Interior Color</label><input type="text" name="int_col" required></div>
                <div class="form-group"><label>Accident History</label><input type="text" name="accident" required></div>
                <div class="form-group"><label>Clean Title</label><input type="text" name="clean_title" required></div>
            </div>
            <button type="submit">Predict Price</button>
        </form>
        {% if prediction %}
            <h2>Predicted Price: ₹{{ prediction }}</h2>
            <h2>Entered Car Details</h2>
            <table>
                <tr><th>Feature</th><th>Value</th></tr>
                {% for key, value in inputs.items() %}
                    <tr><td>{{ key }}</td><td>{{ value }}</td></tr>
                {% endfor %}
            </table>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def form():
    prediction = None
    inputs = {}
    if request.method == 'POST':
        data = request.form.to_dict()
        inputs = data.copy()  # store original user input for display

        df = pd.DataFrame([data])
        for col, le in encoders.items():
            if col in df.columns:
                try:
                    df[col] = le.transform(df[col].astype(str))
                except ValueError:
                    df[col] = -1
        df = df.apply(pd.to_numeric, errors='ignore')
        df = df.reindex(columns=X.columns, fill_value=0)

        prediction = model.predict(df)[0]
        prediction = round(float(prediction), 2)
    return render_template_string(form_html, prediction=prediction, inputs=inputs)

if __name__ == "__main__":
    app.run(debug=True)
