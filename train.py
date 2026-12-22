"""Fit the DIA ranking model on data/train.csv."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "artifacts/model.joblib"


def molecules(smiles):
    result = []
    for i, value in enumerate(smiles, 1):
        mol = Chem.MolFromSmiles(value) if isinstance(value, str) else None
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES at record {i}")
        result.append(mol)
    if not result:
        raise ValueError("Empty input")
    return result


def read_split(name):
    df = pd.read_csv(ROOT / "data" / f"{name}.csv")
    if set(df.Label) != {0, 1}:
        raise ValueError("Expected both binary classes")
    return df


def mixed_kernel(molecules, references=None):
    fp_sources = {
        "morgan2": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096).GetFingerprint,
        "morgan_count": rdFingerprintGenerator.GetMorganGenerator(radius=2).GetSparseCountFingerprint,
        "feature_morgan": rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=4096,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()).GetFingerprint,
        "morgan3": rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096).GetFingerprint,
        "rdk": rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=4096).GetFingerprint,
        "atom_pair": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=4096).GetFingerprint,
        "maccs": MACCSkeys.GenMACCSKeys,
    }
    matrices = {}
    for name, make_fp in fp_sources.items():
        fps = [make_fp(mol) for mol in molecules]
        refs = fps if references is None else [make_fp(mol) for mol in references]
        matrices[name] = np.array([DataStructs.BulkTanimotoSimilarity(fp, refs) for fp in fps])
    return np.mean(list(matrices.values()), axis=0)


def main():
    train = read_split("train")
    kernel = mixed_kernel(molecules(train.SMILES))
    model = SVC(C=10, kernel="precomputed").fit(kernel, train.Label)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump((model, train.SMILES.tolist()), MODEL)
    print(f"Saved {MODEL} using {len(train)} rows")


if __name__ == "__main__":
    main()
