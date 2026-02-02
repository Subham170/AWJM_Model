import pickle
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from tensorflow.keras.models import model_from_json


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "awjm_model.pkl"

app = Flask(__name__)


def load_model():
    """
    Load the trained AWJM model from disk.

    The pickle created in `final_yr_project.py` stores:
    - model_json: Keras model architecture
    - weights: Keras weights
    - scaler_X: StandardScaler for inputs
    - scaler_y: StandardScaler for outputs (kerf, depth)
    """
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)

    # If it's the Keras + scalers dict created in final_yr_project.py
    if isinstance(data, dict) and "model_json" in data and "weights" in data:
        keras_model = model_from_json(data["model_json"])
        keras_model.set_weights(data["weights"])

        return {
            "model": keras_model,
            "scaler_X": data.get("scaler_X"),
            "scaler_y": data.get("scaler_y"),
        }

    # Fallback: return raw object (sklearn model, etc.)
    return data


model = load_model()


def predict_kerf_depth(features):
    """
    Predict kerf width & depth from [hardness, nozzle_dia, traverse_speed, sod].

    Handles:
    - The saved Keras + StandardScaler dict from `final_yr_project.py`
    - A direct estimator with .predict returning [kerf, depth]
    """
    obj = model

    # Case 1: our saved dict with Keras model + scalers
    if isinstance(obj, dict) and "model" in obj:
        keras_model = obj["model"]
        scaler_X = obj.get("scaler_X")
        scaler_y = obj.get("scaler_y")

        x = np.array(features, dtype=np.float32)

        if scaler_X is not None:
            x_scaled = scaler_X.transform(x)
        else:
            x_scaled = x

        y_scaled = keras_model.predict(x_scaled)

        if scaler_y is not None:
            y = scaler_y.inverse_transform(y_scaled)
        else:
            y = y_scaled

        kerf_val = float(y[0][0])
        depth_val = float(y[0][1])
        return kerf_val, depth_val

    # Case 2: generic model with .predict
    if not hasattr(obj, "predict"):
        raise RuntimeError("Loaded model object has no 'predict' method.")

    prediction = obj.predict(features)
    if hasattr(prediction, "tolist"):
        prediction = prediction.tolist()

    first = prediction[0]
    if isinstance(first, (list, tuple)) and len(first) >= 2:
        return float(first[0]), float(first[1])
    return float(first), None


@app.route("/", methods=["GET"])
def index():
    """Serve the frontend; all prediction happens via the JSON API."""
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint to predict kerf and depth."""
    try:
        data = request.get_json(force=True) or {}

        hardness = float(data.get("hardness", 0.0))
        nozzle_dia = float(data.get("nozzle_dia", 0.0))
        traverse_speed = float(data.get("traverse_speed", 0.0))
        sod = float(data.get("sod", 0.0))

        features = [[hardness, nozzle_dia, traverse_speed, sod]]
        kerf, depth = predict_kerf_depth(features)

        return jsonify({"kerf": kerf, "depth": depth}), 200
    except Exception as exc:
        return jsonify({"error": f"{exc}"}), 400


if __name__ == "__main__":
    # For development; in production use a proper WSGI server
    app.run(host="0.0.0.0", port=5000, debug=True)

