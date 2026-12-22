"""Score a CSV containing a SMILES column."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from train import MODEL, mixed_kernel, molecules


def rank(df):
    queries = molecules(df.SMILES)
    if not MODEL.exists():
        raise FileNotFoundError("Run python train.py first")
    model, smiles = joblib.load(MODEL)
    refs = molecules(smiles)
    scores = []
    for i in range(0, len(queries), 256):
        kernel = mixed_kernel(queries[i:i+256], refs)
        scores.extend(model.decision_function(kernel))
    return df.assign(score=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if "SMILES" not in df or "score" in df:
        parser.error("Provide SMILES and remove any existing score column")
    rank(df).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
