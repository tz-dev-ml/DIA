"""Evaluate the saved SVM on the official InterDIA test split."""
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from predict import rank
from train import read_split


def main():
    rows = rank(read_split("test"))
    print(f"ROC-AUC            {roc_auc_score(rows.Label, rows.score):.4f}")
    print(f"Average precision  {average_precision_score(rows.Label, rows.score):.4f}")
    print(f"Accuracy           {accuracy_score(rows.Label, rows.score > 0):.2%}")


if __name__ == "__main__":
    main()
