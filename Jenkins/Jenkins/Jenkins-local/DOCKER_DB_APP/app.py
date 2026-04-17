from flask import Flask, request, jsonify
import pickle
import numpy as np
import sqlite3
import datetime
import os
from waitress import serve

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load ML model
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

LABELS = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}

# Database path
DB_PATH = os.path.join(BASE_DIR, "predictions.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sepal_length REAL NOT NULL,
                sepal_width REAL NOT NULL,
                petal_length REAL NOT NULL,
                petal_width REAL NOT NULL,
                prediction TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()
    finally:
        conn.close()


# Initialize database
init_db()


# -------------------------
# Prediction API
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    if not data:
        return jsonify({"error": "JSON body required"}), 400

    required_fields = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]

    missing = [f for f in required_fields if f not in data]

    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        sl = float(data["sepal_length"])
        sw = float(data["sepal_width"])
        pl = float(data["petal_length"])
        pw = float(data["petal_width"])
    except (ValueError, TypeError):
        return jsonify({"error": "All values must be numeric"}), 400

    features = np.array([[sl, sw, pl, pw]])

    prediction_index = int(model.predict(features)[0])
    prediction_label = LABELS[prediction_index]

    created_at = datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

    conn = get_db()

    try:
        cursor = conn.execute(
            """
            INSERT INTO predictions
            (sepal_length, sepal_width, petal_length, petal_width, prediction, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (sl, sw, pl, pw, prediction_label, created_at),
        )

        conn.commit()
        record_id = cursor.lastrowid

    finally:
        conn.close()

    return jsonify({
        "id": record_id,
        "sepal_length": sl,
        "sepal_width": sw,
        "petal_length": pl,
        "petal_width": pw,
        "prediction": prediction_label,
        "created_at": created_at
    })


# -------------------------
# History API
# -------------------------
@app.route("/history", methods=["GET"])
def history():

    try:
        limit = int(request.args.get("limit", 50))
    except (ValueError, TypeError):
        limit = 50

    limit = min(limit, 200)

    conn = get_db()

    try:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    return jsonify([dict(row) for row in rows])


# -------------------------
# Start Server
# -------------------------
if __name__ == "__main__":
    print("ML Backend running at http://localhost:5001")
    print(f"Database path: {DB_PATH}")

    # IMPORTANT: use 0.0.0.0 for Docker networking
    serve(app, host="0.0.0.0", port=5001)