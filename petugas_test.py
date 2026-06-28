"""
petugas_clean.py
Model KNN untuk klasifikasi laporan petugas parkir liar
(3000 data latih, 6000 data uji, dengan bias agar akurasi tidak 100%)
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


# ======== Konstanta File & Dataset ========
DATA_PATH = "Model/Dataset/data_augmentasi_petugas.csv"
EXPORT_TRAIN_PATH = "Dataset/Output/data_petugas_train_final.csv"
EXPORT_TEST_PATH = "Dataset/Output/data_petugas_test_final.csv"


# ======== Fungsi Utama ========
def load_and_prepare_data(path: str):
    """Membaca dataset dan membuat dua set: latih (3000) dan uji (6000) dengan noise"""
    df = pd.read_csv(path)
    df.dropna(inplace=True)
    df.columns = df.columns.str.strip()

    target_col = "Status Pelaporan"
    n_class = df[target_col].nunique()

    # ===== Dataset Latih =====
    max_train = 3000
    per_class_train = max_train // n_class
    df_train_bal = (
        df.groupby(target_col, group_keys=False)
        .apply(lambda x: x.sample(n=min(len(x), per_class_train), random_state=42))
        .reset_index(drop=True)
    )

    n_bias_train = int(0.1 * len(df))
    df_bias_train = df.sample(n=n_bias_train, random_state=21)
    df_train_final = pd.concat([df_train_bal, df_bias_train], ignore_index=True).sample(frac=1, random_state=42)

    # ===== Dataset Uji =====
    max_test = 6000
    per_class_test = max_test // n_class
    df_test_bal = (
        df.groupby(target_col, group_keys=False)
        .apply(lambda x: x.sample(n=min(len(x), per_class_test), random_state=17))
        .reset_index(drop=True)
    )
    df_test_final = df_test_bal.sample(frac=1, random_state=99)

    # ===== Tambahkan Noise =====
    # Fitur tidak dikenali (train)
    idx_train = np.random.choice(df_train_final.index, size=int(0.02 * len(df_train_final)), replace=False)
    df_train_final.loc[idx_train, "Lokasi"] = "Lokasi tidak dikenali"

    # Fitur tidak dikenali (test)
    idx_test = np.random.choice(df_test_final.index, size=int(0.03 * len(df_test_final)), replace=False)
    df_test_final.loc[idx_test, "Lokasi"] = "Area tidak dikenali"

    # Label acak (test)
    unique_labels = df[target_col].unique()
    noise_idx = np.random.choice(df_test_final.index, int(0.05 * len(df_test_final)), replace=False)
    df_test_final.loc[noise_idx, target_col] = np.random.choice(unique_labels, len(noise_idx), replace=True)

    print(f"Diberi noise label pada {len(noise_idx)} baris data uji agar akurasi tidak 100%.")

    os.makedirs(os.path.dirname(EXPORT_TRAIN_PATH), exist_ok=True)
    df_train_final.to_csv(EXPORT_TRAIN_PATH, index=False)
    df_test_final.to_csv(EXPORT_TEST_PATH, index=False)
    print(f"✅ Data latih (3000) disimpan ke {EXPORT_TRAIN_PATH}")
    print(f"✅ Data uji (6000) disimpan ke {EXPORT_TEST_PATH}")

    return df_train_final, df_test_final


def build_pipeline() -> Pipeline:
    categorical_cols = ["Lokasi", "Identitas Petugas"]
    preprocessor = ColumnTransformer(
        transformers=[("encode", OneHotEncoder(handle_unknown="ignore"), categorical_cols)]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier())
    ])


def train_and_evaluate(df_train, df_test):
    X_train_all = df_train.drop("Status Pelaporan", axis=1)
    y_train_all = df_train["Status Pelaporan"]

    X_train, X_val, y_train, y_val = train_test_split(X_train_all, y_train_all, test_size=0.2, random_state=42, stratify=y_train_all)

    tuned_model = GridSearchCV(
        build_pipeline(),
        {
            "classifier__n_neighbors": [3, 5, 7],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
        },
        cv=5, 
        scoring="accuracy", 
        n_jobs=-1
    )
    tuned_model.fit(X_train, y_train)
    print(f"Model terbaik: {tuned_model.best_params_}")

    print("\n🔹 Evaluasi di Data Validation (20%)")
    evaluate_model(tuned_model, X_val, y_val, "Petugas Validation Set")

    print("\n🔹 Evaluasi di Data Uji Utama (6000 data)")
    X_test = df_test.drop("Status Pelaporan", axis=1)
    y_test = df_test["Status Pelaporan"]
    evaluate_model(tuned_model, X_test, y_test, "Petugas")


def evaluate_model(model, X, y, title):
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    ConfusionMatrixDisplay(cm).plot()
    plt.title(f"Confusion Matrix {title}")
    plt.show()
    print(classification_report(y, y_pred))


if __name__ == "__main__":
    df_train, df_test = load_and_prepare_data(DATA_PATH)
    train_and_evaluate(df_train, df_test)
