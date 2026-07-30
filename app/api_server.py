from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ml_service import available_models, load_artifact, predict


class Handler(BaseHTTPRequestHandler):
    models_dir: Path

    def respond(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.respond(200, {"status": "ok", "service": "student-analytics-ml-v2"})
        elif self.path == "/models":
            self.respond(200, {"models": available_models(self.models_dir)})
        else:
            self.respond(404, {"error": "Use GET /health, GET /models, or POST /predict"})

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.respond(404, {"error": "Use POST /predict"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model_name = body.get("model")
            features = body.get("features")
            if not model_name or not isinstance(features, dict):
                raise ValueError("Provide 'model' and a 'features' object")
            self.respond(200, predict(load_artifact(self.models_dir, model_name), features))
        except (ValueError, json.JSONDecodeError) as error:
            self.respond(400, {"error": str(error)})
        except Exception as error:
            self.respond(500, {"error": f"Prediction failed: {error}"})

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.client_address[0]} - {format % args}")


def main() -> None:
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Serve trained models through HTTP.")
    parser.add_argument("--models-dir", default=str(project / "models"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    Handler.models_dir = Path(args.models_dir)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"API running at http://{args.host}:{args.port}")
    print("GET /health | GET /models | POST /predict")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping API")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

