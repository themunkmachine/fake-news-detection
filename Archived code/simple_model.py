import numpy as np
import pandas as pd
import dask.array as da
import dask.dataframe as dd
from dask_ml.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from text_feature_extractor import process_to_parquet


#### RUN ingest_data.py once first ####


# ── Feature extraction (run once, then comment out) ───────────────────────────
if __name__ == "__main__":
    train_full = dd.read_parquet("Data/data.parquet/train/")
    val_full   = dd.read_parquet("Data/data.parquet/val/")
    test_full  = dd.read_parquet("Data/data.parquet/test/")

    process_to_parquet(train_full, name="X_train", resume=False)
    process_to_parquet(val_full,   name="X_val",   resume=False)
    process_to_parquet(test_full,  name="X_test",  resume=False)
# ── End run-once block ─────────────────────────────────────────────────────────


VALID_LABELS = {
    "bias", "clickbait", "conspiracy", "fake",
    "hate", "junksci", "political", "reliable",
    "rumor", "satire", "unknown", "unreliable",
}


def load_split(name: str):
    df        = dd.read_parquet(f"Data/{name}/")
    label_col = "target" if "target" in df.columns else "type"
    if label_col not in df.columns:
        raise ValueError(f"No label column in Data/{name}/")
    df = df[df[label_col].notnull()]
    df = df[df[label_col].isin(VALID_LABELS)]
    return df.drop(columns=[label_col]).compute(), df[label_col].compute()


X_train, y_train = load_split("X_train")
X_val,   y_val   = load_split("X_val")
X_test,  y_test  = load_split("X_test")


# ── Encode domain (string column) before std() ────────────────────────────────
domain_enc = LabelEncoder()
domain_enc.fit(X_train["domain"].astype(str))

for df in [X_train, X_val, X_test]:
    known_mask   = df["domain"].isin(domain_enc.classes_)
    df["domain"] = np.where(
        known_mask,
        domain_enc.transform(
            df["domain"].where(known_mask, domain_enc.classes_[0]).astype(str)
        ),
        -1,   # unseen domain → -1 sentinel; LR handles as numeric
    )


# ── Drop constant columns ─────────────────────────────────────────────────────
all_nan_cols = X_train.columns[X_train.isna().all()].tolist()
X_train = X_train.drop(columns=all_nan_cols)
X_val   = X_val.drop(columns=all_nan_cols)
X_test  = X_test.drop(columns=all_nan_cols)

stds              = X_train.fillna(0).std()
non_constant_cols = stds[stds > 0].index.tolist()
print(f"Keeping {len(non_constant_cols)}/{len(X_train.columns)} non-constant columns")

X_train = X_train[non_constant_cols].fillna(0)
X_val   = X_val[non_constant_cols].fillna(0)
X_test  = X_test[non_constant_cols].fillna(0)


# ── Label encoding ─────────────────────────────────────────────────────────────
le = LabelEncoder()
le.fit(y_train.astype(str))
print("Classes:", le.classes_)

y_train_enc = le.transform(y_train.astype(str))
y_val_enc   = le.transform(y_val.astype(str))
y_test_enc  = le.transform(y_test.astype(str))


# ── Convert to dask arrays (required for dask_ml.LogisticRegression) ──────────
# dask_ml LR uses an incremental SGD solver that streams chunks — dask arrays
# are the correct input here, unlike sklearn/lgbm which need numpy.
NPARTITIONS = 8

def to_dask_arr(arr: np.ndarray, npartitions: int) -> da.Array:
    chunk = max(1, len(arr) // npartitions)
    return da.from_array(arr, chunks=chunk)

n_features    = len(non_constant_cols)
X_train_arr   = da.from_array(X_train.values, chunks=(len(X_train) // NPARTITIONS, n_features))
X_val_arr     = da.from_array(X_val.values,   chunks=(len(X_val)   // NPARTITIONS, n_features))
X_test_arr    = da.from_array(X_test.values,  chunks=(len(X_test)  // NPARTITIONS, n_features))

y_train_arr   = to_dask_arr(y_train_enc, NPARTITIONS)
y_val_arr     = to_dask_arr(y_val_enc,   NPARTITIONS)
y_test_arr    = to_dask_arr(y_test_enc,  NPARTITIONS)


# ── Train ──────────────────────────────────────────────────────────────────────
# dask_ml LR supports multiclass via one-vs-rest internally
model = LogisticRegression(solver="lbfgs", max_iter=1000)
model.fit(X_train_arr, y_train_arr)


# ── Validation evaluation ──────────────────────────────────────────────────────
# dask_ml.predict() returns a dask array — .compute() is correct here
y_val_pred = le.inverse_transform(model.predict(X_val_arr).compute())
y_val_true = y_val.astype(str)

print("\nValidation Accuracy:", accuracy_score(y_val_true, y_val_pred))
print(classification_report(y_val_true, y_val_pred))


# ── Test set evaluation ────────────────────────────────────────────────────────
y_test_pred = le.inverse_transform(model.predict(X_test_arr).compute())
y_test_true = y_test.astype(str)

print("\nTest Accuracy:", accuracy_score(y_test_true, y_test_pred))
print(classification_report(y_test_true, y_test_pred))


# ── Classification report visualisation ───────────────────────────────────────
def plot_classification_report(
    y_true: pd.Series,
    y_pred: np.ndarray,
    title:  str  = "Classification Report",
    path:   str  = "classification_report.jpg",
) -> None:
    report    = classification_report(y_true, y_pred, output_dict=True)
    df_report = (
        pd.DataFrame(report)
        .transpose()
        .drop(columns=["support"], errors="ignore")   # support clutters the table
        .round(3)
    )

    fig, ax = plt.subplots(figsize=(12, len(df_report) * 0.55 + 1))
    ax.axis("off")
    table = ax.table(
        cellText=df_report.values,
        colLabels=df_report.columns,
        rowLabels=df_report.index,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # Colour-code cells by value for readability
    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == -1:
            cell.set_facecolor("#404040")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            try:
                val = float(cell.get_text().get_text())
                cell.set_facecolor(plt.cm.RdYlGn(val))
            except ValueError:
                pass

    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.show()
    print(f"Saved -> {path}")


plot_classification_report(y_val_true, y_val_pred, "Validation Report", "val_report.jpg")
plot_classification_report(y_test_true, y_test_pred, "Test Report",       "test_report.jpg")
