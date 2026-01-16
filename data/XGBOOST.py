import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier


def run_xgboost(file_path, platform_name):

    print("\nPlatform:", platform_name)

    with open(file_path, "r") as f:
        lines = f.readlines()

    labels = []
    for line in lines:
        if line.startswith("!Sample_characteristics_ch1"):
            values = line.strip().split("\t")[1:]
            for v in values:
                v = v.lower()
                if "autism" in v or "asd" in v:
                    labels.append(1)
                else:
                    labels.append(0)
            break

    y = np.array(labels)

    print("Total samples:", len(y))
    print("ASD samples:", np.sum(y))
    print("Control samples:", len(y) - np.sum(y))

    expression = pd.read_csv(
        file_path,
        sep="\t",
        comment="!",
        index_col=0
    )

    print("Original gene count:", expression.shape[0])

    expression = expression.T

    X = expression.apply(pd.to_numeric, errors="coerce").values
    X = np.nan_to_num(X)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    selector = SelectKBest(score_func=f_classif, k=2000)
    X = selector.fit_transform(X, y)

    print("Genes after feature selection:", X.shape[1])

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    kfold = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    all_true = []
    all_pred = []
    acc_list = []

    fold = 1
    for train_idx, test_idx in kfold.split(X, y):
        print("Training fold", fold)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[test_idx])

        all_true.extend(y[test_idx])
        all_pred.extend(preds)

        acc = accuracy_score(y[test_idx], preds)
        acc_list.append(acc)
        print("Fold accuracy:", f"{acc*100:.2f}%")

        fold += 1

    avg_accuracy = np.mean(acc_list) * 100

    print("Final average accuracy:", f"{avg_accuracy:.2f}%")
    print("Classification report:")
    print(classification_report(all_true, all_pred, target_names=["Control", "ASD"]))


run_xgboost(
    "GSE18123-GPL570_series_matrix.txt",
    "GPL570"
)

run_xgboost(
    "GSE18123-GPL6244_series_matrix.txt",
    "GPL6244"
)
