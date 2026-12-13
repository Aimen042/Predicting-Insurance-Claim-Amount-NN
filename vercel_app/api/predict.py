"""Vercel Python function: POST /api/predict (also serves the web page at /)

Loads the two trained MLPs (exported from Keras to model.json) and runs the
forward pass with NumPy, so the deployment stays far below Vercel's size limit.

Request body (JSON):
    {"age": 45, "sex": "male", "bmi": 31.0, "children": 2,
     "smoker": "yes", "region": "southeast"}

Response (JSON):
    {"predicted_charges": 33691.28, "high_cost_probability": 0.9994,
     "high_cost": true, "threshold": 16717.01}
"""
import json
import os
from http.server import BaseHTTPRequestHandler

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.json")
with open(MODEL_PATH) as f:
    MODEL = json.load(f)

MEAN = np.array(MODEL["scaler_mean"])
SCALE = np.array(MODEL["scaler_scale"])
REGIONS = ["northeast", "northwest", "southeast", "southwest"]


def forward(net, x):
    """Dense -> activation, layer by layer (Dropout is inactive at inference)."""
    for layer in net:
        x = x @ np.array(layer["W"]) + np.array(layer["b"])
        if layer["activation"] == "relu":
            x = np.maximum(x, 0.0)
        elif layer["activation"] == "sigmoid":
            x = 1.0 / (1.0 + np.exp(-x))
    return x


def validate(data):
    age = int(data["age"])
    bmi = float(data["bmi"])
    children = int(data["children"])
    sex = str(data["sex"]).lower()
    smoker = str(data["smoker"]).lower()
    region = str(data["region"]).lower()
    if not 18 <= age <= 100:
        raise ValueError("age must be between 18 and 100")
    if not 10 <= bmi <= 70:
        raise ValueError("bmi must be between 10 and 70")
    if not 0 <= children <= 10:
        raise ValueError("children must be between 0 and 10")
    if sex not in ("male", "female"):
        raise ValueError("sex must be 'male' or 'female'")
    if smoker not in ("yes", "no"):
        raise ValueError("smoker must be 'yes' or 'no'")
    if region not in REGIONS:
        raise ValueError("region must be one of " + ", ".join(REGIONS))
    return age, sex, bmi, children, smoker, region


def predict(data):
    age, sex, bmi, children, smoker, region = validate(data)
    lo, hi = MODEL["bmi_clip"]
    row = {
        "age": age,
        "sex": 1 if sex == "male" else 0,
        "bmi": min(max(bmi, lo), hi),  # same outlier capping as in training
        "children": children,
        "smoker": 1 if smoker == "yes" else 0,
    }
    for r in REGIONS:
        row[f"region_{r}"] = 1 if region == r else 0
    x = np.array([[row[name] for name in MODEL["features"]]], dtype=float)
    x = (x - MEAN) / SCALE  # StandardScaler fitted on the training set

    charges = float(np.expm1(forward(MODEL["regressor"], x)[0, 0]))
    prob = float(forward(MODEL["classifier"], x)[0, 0])
    return {
        "predicted_charges": round(charges, 2),
        "high_cost_probability": round(prob, 4),
        "high_cost": prob > 0.5,
        "threshold": round(MODEL["threshold"], 2),
    }


class handler(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204, {})

    def do_GET(self):
        self._send(200, {"status": "ok", "usage": "POST JSON with age, sex, bmi, children, smoker, region"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, predict(data))
        except KeyError as e:
            self._send(400, {"error": f"Missing field: {e.args[0]}"})
        except (ValueError, TypeError) as e:
            self._send(400, {"error": f"Invalid input: {e}"})


# ---------------------------------------------------------------------------
# WSGI application (Vercel's primary Python entrypoint: the variable `app`).
# It answers POST /api/predict and also serves index.html for every other GET,
# so the app works whether Vercel routes only /api/* or every URL to Python.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_JSON_HEADERS = [
    ("Content-Type", "application/json"),
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Methods", "POST, GET, OPTIONS"),
    ("Access-Control-Allow-Headers", "Content-Type"),
]


def _read_index():
    for folder in (os.path.dirname(_HERE), os.getcwd()):
        path = os.path.join(folder, "index.html")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
    return b"<h1>Insurance Claim Predictor</h1><p>index.html not found. Use POST /api/predict.</p>"


def app(environ, start_response):
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = environ.get("PATH_INFO", "/")

    def reply(status, payload):
        body = json.dumps(payload).encode()
        start_response(status, _JSON_HEADERS + [("Content-Length", str(len(body)))])
        return [body]

    if path.rstrip("/") == "/api/predict":
        if method == "OPTIONS":
            return reply("204 No Content", {})
        if method == "GET":
            return reply("200 OK", {"status": "ok", "usage": "POST JSON with age, sex, bmi, children, smoker, region"})
        if method == "POST":
            try:
                length = int(environ.get("CONTENT_LENGTH") or 0)
                data = json.loads(environ["wsgi.input"].read(length) or b"{}")
                return reply("200 OK", predict(data))
            except KeyError as e:
                return reply("400 Bad Request", {"error": f"Missing field: {e.args[0]}"})
            except (ValueError, TypeError) as e:
                return reply("400 Bad Request", {"error": f"Invalid input: {e}"})
        return reply("405 Method Not Allowed", {"error": "use POST"})

    if method == "GET":
        body = _read_index()
        start_response("200 OK", [("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(body)))])
        return [body]
    return reply("404 Not Found", {"error": "not found"})
