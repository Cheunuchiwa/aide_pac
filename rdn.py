# -*- coding: utf-8 -*-
"""
Created on Sat Jun 13 11:47:54 2026

@author: cheun
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models ,callbacks
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

X = pd.read_csv(r"C:\Users\cheun\OneDrive\Documents\VPProjects\datasetX_final.csv")
y = pd.read_csv(r"C:\Users\cheun\OneDrive\Documents\VPProjects\datasetY_final.csv")

from etl_pac import (
    extract_all,
    clean_rpg,
    clean_historique_aides,
    generate_synthetic_dataset,
    build_feature_dataset,
)


SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_dataset():
    print("=== Chargement des données via la pipeline ETL ===")
    extracted = extract_all()
    _ = clean_rpg(extracted["rpg_files"])
    _ = clean_historique_aides(extracted["historique_aides_files"])
 
    df = generate_synthetic_dataset(n_samples=20000)
    X, y, prep_info = build_feature_dataset(df)
    return X, y, prep_info


# ===========================================================================
# 2. Split train / val / test
# ===========================================================================
def split_data(X, y, test_size=0.15, val_size=0.15, seed=SEED):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), random_state=seed
    )
    val_ratio = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_ratio), random_state=seed
    )
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ===========================================================================
# 3. Construction du modèle
# ===========================================================================
def build_model(n_features):
    model = models.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)  # régression : montant en euros
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mae",
        metrics=["mae", "mse"]
    )
    return model


# ===========================================================================
# 4. Entraînement
# ===========================================================================
def train_model(model, X_train, y_train, X_val, y_val, epochs=100, batch_size=64):
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=2
    )
    return history


# ===========================================================================
# 5. Évaluation
# ===========================================================================
def evaluate_model(model, X_test, y_test, scaler_y=None, name="MLP"):
    y_pred = model.predict(X_test, verbose=0).flatten()

    if scaler_y is not None:
        y_pred = scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
        y_test_real = scaler_y.inverse_transform(y_test.values.reshape(-1, 1)).flatten()
    else:
        y_test_real = y_test.values if hasattr(y_test, "values") else y_test

    mae = mean_absolute_error(y_test_real, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_real, y_pred))
    r2 = r2_score(y_test_real, y_pred)

    print(f"\n--- Évaluation {name} ---")
    print(f"MAE  : {mae:.2f} €")
    print(f"RMSE : {rmse:.2f} €")
    print(f"R²   : {r2:.4f}")
    return mae, rmse, r2


def evaluate_baseline(X_train, y_train, X_test, y_test):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n--- Baseline: Régression linéaire ---")
    print(f"MAE  : {mae:.2f} €")
    print(f"RMSE : {rmse:.2f} €")
    print(f"R²   : {r2:.4f}")
    return mae, rmse, r2


# ===========================================================================
# MAIN
# ===========================================================================
if __name__ == "__main__":
    # 1. Chargement
    X, y, prep_info = load_dataset()
    # 2. Split (avant scaling pour éviter toute fuite de données)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # 3. Standardisation des features
    scaler_X = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    X_test_s = scaler_X.transform(X_test)

    # Standardisation de la cible (aide à la convergence)
    scaler_y = StandardScaler()
    y_train_s = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    y_val_s = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()
    y_test_s = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

    # 4. Construction et entraînement du modèle
    model = build_model(n_features=X_train_s.shape[1])
    model.summary()

    history = train_model(model, X_train_s, y_train_s, X_val_s, y_val_s)

    # 5. Évaluation
    evaluate_model(model, X_test_s, pd.Series(y_test_s), scaler_y=scaler_y, name="MLP")
    evaluate_baseline(X_train_s, y_train.values, X_test_s, y_test.values)

    # 6. Sauvegarde
    model.save("model_pac.keras")
    joblib.dump(scaler_X, "scaler_X.pkl")
    joblib.dump(scaler_y, "scaler_y.pkl")
    joblib.dump(prep_info, "prep_info.pkl")
    print("\nModèle et scalers sauvegardés : model_pac.keras, scaler_X.pkl, scaler_y.pkl, prep_info.pkl")