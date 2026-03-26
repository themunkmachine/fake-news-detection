import numpy as np
import pandas as pd
import dask.dataframe as dd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder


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


# ── Encode domain (string categorical) separately ─────────────────────────────
domain_enc = LabelEncoder()
domain_enc.fit(X_train["domain"].astype(str))

for df in [X_train, X_val, X_test]:
    known_mask   = df["domain"].isin(domain_enc.classes_)
    df["domain"] = np.where(
        known_mask,
        domain_enc.transform(df["domain"].where(known_mask, domain_enc.classes_[0]).astype(str)),
        -1,   # unseen domain at val/test time → -1 sentinel
    )


# ── Feature diagnostics ────────────────────────────────────────────────────────
print("--- Feature diagnostics ---")
print(f"Total columns       : {len(X_train.columns)}")
print(f"All-NaN columns     : {X_train.isna().all().sum()}")
print(f"Std distribution    :\n{X_train.fillna(0).std().describe()}")

# Stage 1: drop all-NaN columns
all_nan_cols = X_train.columns[X_train.isna().all()].tolist()
X_train = X_train.drop(columns=all_nan_cols)
X_val   = X_val.drop(columns=all_nan_cols)
X_test  = X_test.drop(columns=all_nan_cols)
print(f"\nDropped {len(all_nan_cols)} all-NaN columns")

# Stage 2: drop constant numeric columns
stds              = X_train.fillna(0).std()
non_constant_cols = stds[stds > 0].index.tolist()
print(f"Keeping {len(non_constant_cols)}/{len(X_train.columns)} non-constant columns")

X_train = X_train[non_constant_cols].fillna(0).values
X_val   = X_val[non_constant_cols].fillna(0).values
X_test  = X_test[non_constant_cols].fillna(0).values


# ── Label encoding ─────────────────────────────────────────────────────────────
le = LabelEncoder()
le.fit(y_train.astype(str))
print("Classes:", le.classes_)

y_train_enc = le.transform(y_train.astype(str))
y_val_enc   = le.transform(y_val.astype(str))
y_test_enc  = le.transform(y_test.astype(str))


# ── Train models ───────────────────────────────────────────────────────────────
model1 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model2 = HistGradientBoostingClassifier(max_iter=100, random_state=42)
model3 = LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1)

for i, model in enumerate([model1, model2, model3], 1):
    print(f"\nTraining model {i}: {model.__class__.__name__}")
    model.fit(X_train, y_train_enc)


# ── Validation evaluation ──────────────────────────────────────────────────────
model_names = ["RandomForest", "HistGradientBoosting", "LightGBM"]

for name, model in zip(model_names, [model1, model2, model3]):
    y_val_pred = le.inverse_transform(model.predict(X_val))
    y_val_true = y_val.astype(str)

    print(f"\n{'='*50}")
    print(f"{name} — Validation Accuracy: {accuracy_score(y_val_true, y_val_pred):.4f}")
    print(classification_report(y_val_true, y_val_pred))


# ── Final test set evaluation ──────────────────────────────────────────────────
print("\n" + "="*50)
print("FINAL TEST SET RESULTS")
print("="*50)

for name, model in zip(model_names, [model1, model2, model3]):
    y_test_pred = le.inverse_transform(model.predict(X_test))
    y_test_true = y_test.astype(str)

    print(f"\n{name} — Test Accuracy: {accuracy_score(y_test_true, y_test_pred):.4f}")
    print(classification_report(y_test_true, y_test_pred))
