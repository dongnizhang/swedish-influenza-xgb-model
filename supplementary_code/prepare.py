"""Write only the frozen model's 33 historical forecast CSVs directly into a fresh folder."""

import argparse
from datetime import date
from pathlib import Path

import data_io
import model
from io_utils import export, write_csv


def generate_retrospective(output, data_root=data_io.DEFAULT_DATA_ROOT):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    model.read_frozen()
    history, rounds = data_io.historical_manifest(data_root)
    sources = [history / r["input_file"] for r in rounds]
    hashes = {str(p.resolve()): model.sha256(p) for p in sources}
    for i, row in enumerate(rounds, 1):
        reference = date.fromisoformat(row["reference_date"])
        rows, _ = data_io.round_input(reference, data_root=data_root)
        values, _ = model.forecast_with_audit(rows, reference)
        write_csv(output / f"{reference}-{model.MODEL_ID}.csv", export(reference, values))
        if i % 11 == 0:
            print(f"Frozen zhang-xgb: {i}/33 rounds", flush=True)
    if any(model.sha256(Path(p)) != value for p, value in hashes.items()):
        raise ValueError("Case data changed during generation")
    model.read_frozen()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Fresh directory to contain only the 33 forecast CSVs")
    parser.add_argument("--hub-root", type=Path, default=data_io.DEFAULT_DATA_ROOT,
                        help="Optional external Hub root; default uses the bundled fixed inputs")
    args = parser.parse_args()
    print(generate_retrospective(args.output_dir, args.hub_root))


if __name__ == "__main__":
    main()
