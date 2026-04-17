from flask import Flask, render_template, request
import requests
from waitress import serve
import os

app = Flask(__name__)



BACKEND_URL = os.getenv("BACKEND_URL", "http://dbservice:5001")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = {
        "sepal_length": request.form.get("sepal_length"),
        "sepal_width": request.form.get("sepal_width"),
        "petal_length": request.form.get("petal_length"),
        "petal_width": request.form.get("petal_width"),
    }

    try:
        response = requests.post(
            f"{BACKEND_URL}/predict",
            json=data,
            timeout=10,
        )
        response.raise_for_status()  
        result = response.json()

    except requests.exceptions.Timeout:
        result = {"error": "Request to backend timed out."}

    except requests.exceptions.ConnectionError:
        result = {"error": "Could not connect to the backend service."}

    except requests.exceptions.HTTPError as e:
        result = {"error": f"Backend returned an error: {e}"}

    except Exception as e:
        result = {"error": str(e)}

    return render_template("index.html", result=result)


@app.route("/history")
def history():
    history_data = []
    error = None

    try:
        response = requests.get(
            f"{BACKEND_URL}/history",
            timeout=10,
        )
        response.raise_for_status()
        history_data = response.json()

    except requests.exceptions.Timeout:
        error = "Backend timed out. Make sure the backend server is running on port 5001."

    except requests.exceptions.ConnectionError:
        error = "Could not connect to the backend on port 5001. Is it running?"

    except requests.exceptions.HTTPError as e:
        error = f"Backend returned an error: {e}"

    except Exception as e:
        error = f"Unexpected error: {e}"

    return render_template("history.html", history=history_data, error=error)


if __name__ == "__main__":
    print("Frontend running at http://localhost:5000")
    serve(app, host="0.0.0.0", port=5000)