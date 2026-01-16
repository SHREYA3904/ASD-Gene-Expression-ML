import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score


def run_random_forest(file_path, platform_name):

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

    print("Gene expression shape (genes x samples):", expression.shape)

    csv_name = "gene_expression_" + platform_name + ".csv"
    expression.to_csv(csv_name)
    print("Gene expression saved as:", csv_name)

    expression = expression.T

    X = expression.apply(pd.to_numeric, errors="coerce").values
    X = np.nan_to_num(X)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=300,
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

    for train_index, test_index in kfold.split(X, y):
        model.fit(X[train_index], y[train_index])
        predictions = model.predict(X[test_index])

        all_true.extend(y[test_index])
        all_pred.extend(predictions)

        acc = accuracy_score(y[test_index], predictions)
        acc_list.append(acc)

    avg_accuracy = np.mean(acc_list) * 100

    print("Average accuracy:", f"{avg_accuracy:.2f}%")
    print("Classification report:")
    print(classification_report(all_true, all_pred, target_names=["Control", "ASD"]))


run_random_forest(
    "GSE18123-GPL570_series_matrix.txt",
    "GPL570"
)

run_random_forest(
    "GSE18123-GPL6244_series_matrix.txt",
    "GPL6244"
)
