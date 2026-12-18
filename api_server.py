"""HTTP inference server connecting the PhishTrap ML model to the Next.js frontend."""

import json
import os
import signal
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import load_data
from src.evaluate import build_performance_payload
from src.feature_extractor import extract_features
from src.preprocessing import features as FEATURE_NAMES, prepare_data
from src.train import train_models

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "phishing_model.pkl"
METRICS_PATH = PROJECT_ROOT / "models" / "performance_metrics.json"
TMP_MODEL_DIR = Path(tempfile.gettempdir()) / "phishtrap_models"
TMP_MODEL_PATH = TMP_MODEL_DIR / "phishing_model.pkl"
TMP_METRICS_PATH = TMP_MODEL_DIR / "performance_metrics.json"


def load_dotenv(env_path: Path = PROJECT_ROOT / ".env") -> None:
    """Populate os.environ from a local .env file without overriding existing environment vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_dotenv()


def _train_in_memory():
    """Train Random Forest & Logistic Regression from dataset without assuming writable repo disk."""
    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)
    rf, lr = train_models(X_train, y_train)
    metrics = build_performance_payload(rf, lr, X_train, X_test, y_test, FEATURE_NAMES)

    # Best-effort cache in /tmp for warm serverless reuse (never fail if read-only)
    try:
        TMP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf, TMP_MODEL_PATH)
        TMP_METRICS_PATH.write_text(json.dumps(metrics), encoding="utf-8")
    except OSError:
        pass

    return rf, metrics


def load_artifacts():
    """Load trained model and metrics; falls back to /tmp or in-memory training if incompatible."""
    candidates = [
        (MODEL_PATH, METRICS_PATH),
        (TMP_MODEL_PATH, TMP_METRICS_PATH),
    ]
    for model_file, metrics_file in candidates:
        if model_file.exists() and metrics_file.exists():
            try:
                model = joblib.load(model_file)
                metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
                return model, metrics
            except Exception as exc:
                print(f"Skipping incompatible or unreadable model at {model_file}: {exc}")

    print("Training model in memory from dataset/phishtrap_full.csv...")
    return _train_in_memory()


def predict_single_url(model, url: str) -> dict:
    """Extract the 16 lexical URL features and run Random Forest probability inference."""
    cleaned = url.strip()
    feature_values = extract_features(cleaned)
    feature_frame = pd.DataFrame([feature_values], columns=FEATURE_NAMES)
    probability = float(model.predict_proba(feature_frame)[0][1])
    label = "Phishing" if probability >= 0.5 else "Legitimate"

    feature_dict = {
        name: (round(float(val), 4) if name == "entropy" else int(val))
        for name, val in zip(FEATURE_NAMES, feature_values)
    }

    return {
        "url": cleaned,
        "label": label,
        "prediction": label,
        "probability": round(probability, 4),
        "phishing_probability": round(probability * 100, 1),
        "features": feature_dict,
    }


def _normalize_route(raw_path: str) -> str:
    """Strip query string and optional /api prefix so routes work both directly and on Vercel."""
    path = raw_path.split("?", 1)[0]
    if path == "/api" or path == "/api/index":
        return "/"
    if path.startswith("/api/"):
        return path[4:]
    return path


def make_handler(model, metrics, allowed_origin: str):
    """Create a request handler class bound to the preloaded model and metrics."""

    class PhishTrapHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status_code: int, payload: dict, head_only: bool = False) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self) -> None:
            self._handle_get(head_only=True)

        def do_GET(self) -> None:
            self._handle_get(head_only=False)

        def _handle_get(self, head_only: bool) -> None:
            path = _normalize_route(self.path)
            if path in ("/", "/health"):
                self._send_json(
                    200,
                    {
                        "service": "PhishTrap ML API",
                        "status": "ok",
                        "model_loaded": model is not None,
                        "dataset_samples": metrics.get("totalSamples", 0),
                    },
                    head_only=head_only,
                )
                return

            if path == "/performance":
                self._send_json(200, metrics, head_only=head_only)
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"}, head_only=head_only)

        def do_POST(self) -> None:
            path = _normalize_route(self.path)
            if path != "/predict":
                self._send_json(404, {"error": f"Unknown endpoint: {path}"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return

            raw_body = self.rfile.read(content_length) if content_length > 0 else b""
            try:
                data = json.loads(raw_body.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Request body must be valid JSON."})
                return

            url = data.get("url")
            if not isinstance(url, str) or not url.strip():
                self._send_json(400, {"error": "Field 'url' must be a non-empty string."})
                return

            try:
                result = predict_single_url(model, url)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                self._send_json(500, {"error": f"Inference failed: {exc}"})
                return

            self._send_json(200, result)

        def log_message(self, format: str, *args) -> None:
            try:
                client = self.address_string()
            except Exception:
                client = "vercel"
            print(f"[API] {client} - {format % args}")

    return PhishTrapHandler


def serve():
    """Start the PhishTrap ML inference HTTP server."""
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    allowed_origin = os.environ.get("ALLOWED_ORIGINS", "*")

    model, metrics = load_artifacts()
    handler_cls = make_handler(model, metrics, allowed_origin)
    server = ThreadingHTTPServer((host, port), handler_cls)

    def _shutdown_handler(signum, _frame):
        print(f"\nReceived signal {signum}; shutting down PhishTrap ML API...")
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _shutdown_handler)

    print(f"PhishTrap ML API running at http://{host}:{port}")
    print("Endpoints: GET /health | GET /performance | POST /predict")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down PhishTrap ML API...")
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
