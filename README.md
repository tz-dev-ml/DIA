# Ranking compounds for drug-induced autoimmunity

I investigated how well molecular structure can help prioritize compounds labeled positive for drug-induced autoimmunity in the InterDIA dataset. I trained a support vector machine (SVM) on both positive and negative examples. For each pair of compounds, I averaged the Tanimoto similarities across seven RDKit fingerprints.

## Benchmark results

The original InterDIA split contains 477 training compounds and 120 test compounds.

| Model | Test ROC-AUC | Accuracy |
|---|---:|---:|
| [InterDIA](https://doi.org/10.1016/j.tox.2025.154064) (published) | 0.8930 | 85.00% |
| Fingerprint SVM (this project) | 0.9185 | 88.33% |

I compared my results with the figures reported in the InterDIA paper. The accuracy difference corresponds to four additional correct predictions on this test set. I did not test the difference for statistical significance.

### Precision and recall

I measured **0.8384 average precision** across the 120 test compounds. At the default threshold (orange marker), 19 of the 22 compounds the SVM flagged were positive (86.4% precision). The model identified 19 of 30 positives (63.3% recall).

![Precision-recall curve with average precision of 0.8384 and positive prevalence of 25%](images/precision_recall.png)

## Validation

After standardization, I found four test compounds that shared molecular connectivity with training compounds. When I excluded them, test ROC-AUC fell to 0.9084.

I also ran five-fold cross-validation on the training set, keeping compounds with the same generic scaffold in the same fold. Mean ROC-AUC was **0.803 across 20 runs** and 0.501 across 50 runs with shuffled labels. I kept the original model settings because Optuna tuning did not improve performance in nested cross-validation.

I ran these additional checks during development. The commands below reproduce the original benchmark split only.

## Interpretation

I use the scores to rank compounds for follow-up. The lower scaffold-validation score suggests that performance may drop for unfamiliar chemical structures. The model uses molecular structure alone and does not estimate an individual patient's risk. A negative prediction does not establish drug safety.

## Quick start

Create a Python 3.14 virtual environment and a `data/` directory. Save the original [training CSV](https://raw.githubusercontent.com/Huangxiaojie2024/InterDIA/6e92ff327527ec95dafc11c199c2857631dc0eea/DataSet/DIA_trainingset_RDKit_descriptors.csv) as `data/train.csv` and the [test CSV](https://raw.githubusercontent.com/Huangxiaojie2024/InterDIA/6e92ff327527ec95dafc11c199c2857631dc0eea/DataSet/DIA_testset_RDKit_descriptors.csv) as `data/test.csv`. The scripts use only the `SMILES` and `Label` columns.

```sh
python -m pip install -r requirements.txt
python train.py
python test.py
```

Training saves the model to `artifacts/model.joblib`. Testing loads that model and prints the benchmark metrics.

## Score new compounds

Prepare a CSV with a `SMILES` column and choose a new output filename.

```sh
python predict.py compounds.csv predictions.csv
```

The output preserves the input rows and adds a `score` column. Sort by descending score to see the highest-ranked compounds first.


## Dataset source

The training and test CSV files in `data/` are the original InterDIA dataset splits. The source files are [DIA_trainingset_RDKit_descriptors.csv](https://raw.githubusercontent.com/Huangxiaojie2024/InterDIA/6e92ff327527ec95dafc11c199c2857631dc0eea/DataSet/DIA_trainingset_RDKit_descriptors.csv) and [DIA_testset_RDKit_descriptors.csv](https://raw.githubusercontent.com/Huangxiaojie2024/InterDIA/6e92ff327527ec95dafc11c199c2857631dc0eea/DataSet/DIA_testset_RDKit_descriptors.csv) from the [InterDIA project](https://github.com/Huangxiaojie2024/InterDIA/tree/6e92ff327527ec95dafc11c199c2857631dc0eea/DataSet).
