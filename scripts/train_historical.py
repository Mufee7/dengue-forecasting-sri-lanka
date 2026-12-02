"""Validate the fixed historical split, or train and save a separate comparison."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
from collections import Counter
from datetime import date
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
CUTOFF = date(2023, 1, 7)
PARAMS = dict(objective="reg:squarederror", tree_method="hist", device="cpu",
              max_depth=4, eta=0.05, seed=42, nthread=1, subsample=1.0,
              colsample_bytree=1.0)
ROUNDS = 200


def snapshot(filename, hashes):
    data = (DATA / filename).read_bytes()
    hashes[filename] = hashlib.sha256(data).hexdigest()
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")))


def split_data():
    hashes = {}
    weekly = {}
    for row in snapshot("dengue_climate_weekly.csv", hashes):
        key = row["district"], row["start.date"]
        if key in weekly:
            raise ValueError(f"Duplicate weekly key {key}")
        weekly[key] = row

    rows = list(snapshot("dengue_forecasting_features.csv", hashes))
    seen = set()
    for row in rows:
        key = row["district"], row["start.date"]
        if key in seen:
            raise ValueError(f"Duplicate feature key {key}")
        seen.add(key)
        target = weekly[row["district"], row["next_start_date"]]
        start = date.fromisoformat(row["start.date"])
        end = date.fromisoformat(target["end.date"])
        if not start < date.fromisoformat(row["next_start_date"]) <= end:
            raise ValueError(f"Invalid target dates for {key}")
        if float(target["cases"]) != float(row["cases_next_week"]):
            raise ValueError(f"Target count mismatch for {key}")
        row["target_end"] = end.isoformat()
        row["split"] = "boundary"
        if end < CUTOFF:
            row["split"] = "train"
        elif start >= CUTOFF:
            row["split"] = "evaluation"

    counts = dict(Counter(row["split"] for row in rows))
    if counts != {"train": 4130, "boundary": 5, "evaluation": 770}:
        raise ValueError(f"Unexpected historical split: {counts}")
    return rows, hashes, counts


def metrics(actual, predicted):
    errors = [a - p for a, p in zip(actual, predicted, strict=True)]
    return {"mae": math.fsum(map(abs, errors)) / len(errors),
            "rmse": math.sqrt(math.fsum(e * e for e in errors) / len(errors))}


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/historical-xgb")
    args = parser.parse_args()
    rows, hashes, counts = split_data()
    evaluation = [r for r in rows if r["split"] == "evaluation"]
    actual = [float(r["cases_next_week"]) for r in evaluation]
    baseline = [float(r["cases"]) for r in evaluation]
    persistence = metrics(actual, baseline)
    if (round(persistence["mae"], 4), round(persistence["rmse"], 4)) != (29.9416, 57.2169):
        raise ValueError(f"Unexpected persistence scores: {persistence}")
    print(f"Training {counts['train']}, excluded boundary {counts['boundary']}, evaluation {counts['evaluation']}")
    print(f"Persistence MAE {persistence['mae']:.4f}, RMSE {persistence['rmse']:.4f}")
    if args.validate_only:
        return

    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    import numpy as np
    import xgboost as xgb
    sys.path.insert(0, str(ROOT / "app"))
    from inference import encode_record

    train = [r for r in rows if r["split"] == "train"]
    def matrix(records):
        return xgb.DMatrix(np.vstack([encode_record(r) for r in records]), nthread=1)

    inputs = matrix(train)
    inputs.set_label([float(r["cases_next_week"]) for r in train])
    model = xgb.train(PARAMS, inputs, num_boost_round=ROUNDS)
    test = matrix(evaluation)
    raw = model.predict(test)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite model prediction")
    predictions = np.maximum(raw, 0).tolist()
    scores = {"persistence": persistence, "xgboost": metrics(actual, predictions)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        out = Path(temp) / "run"
        out.mkdir()
        artifact = out / "historical.ubj"
        model.save_model(artifact)
        loaded = xgb.Booster(params={"nthread": 1})
        loaded.load_model(artifact)
        if not np.array_equal(raw, loaded.predict(test)):
            raise ValueError("Reloaded artifact predictions differ")
        fields = ["district", "start.date", "next_start_date", "target_end", "split"]
        write_csv(out / "split.csv", rows, fields)
        records = (dict(r, persistence=b, xgboost=p)
                   for r, b, p in zip(evaluation, baseline, predictions, strict=True))
        write_csv(out / "predictions.csv", records, fields + ["cases_next_week", "persistence", "xgboost"])
        report = dict(input_sha256=hashes, cutoff=CUTOFF.isoformat(), counts=counts,
                      split_rule="Train target_end < cutoff; evaluate start.date >= cutoff; exclude remainder.",
                      parameters=PARAMS, rounds=ROUNDS, python=sys.version,
                      packages={p: version(p) for p in ("numpy", "scipy", "xgboost")},
                      prediction_rule="Clip model forecasts at zero", metrics=scores,
                      reload_exact=True, artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
        (out / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        out.rename(args.output)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
