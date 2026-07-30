from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml_service import available_models, load_artifact, predict


def main() -> None:
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Query a trained student/faculty model.")
    parser.add_argument("--models-dir", default=str(project / "models"))
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--model")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input-file")
    inputs.add_argument("--input-json")
    args = parser.parse_args()
    if args.list_models:
        print(json.dumps(available_models(args.models_dir), indent=2))
        return
    if not args.model:
        parser.error("--model is required")
    if not args.input_file and not args.input_json:
        parser.error("Provide --input-file or --input-json")
    if args.input_file:
        features = json.loads(Path(args.input_file).read_text(encoding="utf-8"))
    else:
        features = json.loads(args.input_json)
    artifact = load_artifact(args.models_dir, args.model)
    print(json.dumps(predict(artifact, features), indent=2))


if __name__ == "__main__":
    main()

