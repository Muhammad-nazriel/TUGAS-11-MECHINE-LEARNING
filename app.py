from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

app = Flask(__name__, static_folder='.', static_url_path='')

# =======================
#  LOAD DATA & TRAIN MODEL
# =======================
df = pd.read_csv("wine.csv")

# Encode label: bad -> 0, good -> 1
df["quality"] = df["quality"].map({"bad": 0, "good": 1})

feature_cols = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide",
    "density", "pH", "sulphates", "alcohol"
]

X = df[feature_cols].values
y = df["quality"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

K_OPT = 9  # samakan dengan yang kamu pakai di notebook
model = KNeighborsClassifier(n_neighbors=K_OPT)
model.fit(X_train_scaled, y_train)

# hitung akurasi untuk ditampilkan di web
y_pred_test = model.predict(X_test_scaled)
accuracy = round(accuracy_score(y_test, y_pred_test) * 100, 2)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    proba = None
    error_msg = None

    if request.method == "POST":
        try:
            input_values = []
            for col in feature_cols:
                val_str = request.form.get(col.replace(" ", "_"))
                val = float(val_str)
                input_values.append(val)

            input_array = np.array(input_values).reshape(1, -1)
            input_scaled = scaler.transform(input_array)

            pred = model.predict(input_scaled)[0]
            pred_proba = model.predict_proba(input_scaled)[0][pred]

            prediction = "Good Quality Wine" if pred == 1 else "Bad Quality Wine"
            proba = round(float(pred_proba) * 100, 2)

        except Exception as e:
            error_msg = f"Terjadi error: {e}"

    return render_template(
        "index.html",
        feature_cols=feature_cols,
        prediction=prediction,
        proba=proba,
        k_value=K_OPT,
        accuracy=accuracy,
        error_msg=error_msg
    )


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
