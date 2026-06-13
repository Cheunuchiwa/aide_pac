"""
Application Streamlit : prédiction des aides PAC via le réseau de neurones
entraîné (model_pac.keras + scalers).

Lancement :
    streamlit run app_pac.py

Prérequis (mêmes dossier) :
    - model_pac.keras
    - scaler_X.pkl
    - scaler_y.pkl
    - prep_info.pkl
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# Doit correspondre aux dictionnaires utilisés dans etl_pac.py
REGIONS = ["Bretagne", "Nouvelle-Aquitaine", "Occitanie", "Normandie",
           "Hauts-de-France", "Auvergne-Rhone-Alpes", "Grand Est"]
CULTURES = ["BLE", "MAIS", "ORGE", "COLZA", "TOURNESOL", "PRAIRIE", "VIGNE", "LEGUMES", "AUTRE"]
ZONES = ["PLAINE", "DEFAVORISEE_SIMPLE", "MONTAGNE"]


st.set_page_config(page_title="Prédiction des aides PAC", page_icon="🌾", layout="centered")


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("model_pac.keras")
    scaler_X = joblib.load("scaler_X.pkl")
    scaler_y = joblib.load("scaler_y.pkl")
    prep_info = joblib.load("prep_info.pkl")
    return model, scaler_X, scaler_y, prep_info


def build_feature_vector(region, culture, zone, surface_ha, bio, jeune_agri, prep_info):
    """Construit un vecteur de features dans le même ordre/encodage
    que celui utilisé lors de l'entraînement (one-hot + normalisation)."""
    feature_columns = prep_info["feature_columns"]
    surface_min = prep_info["surface_min"]
    surface_max = prep_info["surface_max"]

    row = {col: 0 for col in feature_columns}

    row["bio"] = int(bio)
    row["jeune_agriculteur"] = int(jeune_agri)

    surface_norm = (surface_ha - surface_min) / (surface_max - surface_min)
    row["surface_ha_norm"] = surface_norm

    region_col = f"region_{region}"
    culture_col = f"code_culture_{culture}"
    zone_col = f"zone_{zone}"

    for col in (region_col, culture_col, zone_col):
        if col in row:
            row[col] = 1
        else:
            st.warning(f"Colonne inconnue dans le modèle : {col}")

    X = pd.DataFrame([row], columns=feature_columns)
    return X


def main():
    st.title("🌾 Prédiction des aides PAC")
    st.write(
        "Estimez le montant prévisionnel d'une aide PAC à partir des "
        "caractéristiques de la parcelle, via un réseau de neurones."
    )

    try:
        model, scaler_X, scaler_y, prep_info = load_artifacts()
    except Exception as e:
        st.error(
            "Impossible de charger le modèle. Assurez-vous que "
            "model_pac.keras, scaler_X.pkl, scaler_y.pkl et prep_info.pkl "
            "sont présents dans le dossier de l'application.\n\n"
            f"Erreur : {e}"
        )
        st.stop()

    st.subheader("Caractéristiques de la parcelle")

    col1, col2 = st.columns(2)

    with col1:
        region = st.selectbox("Région", REGIONS)
        culture = st.selectbox("Culture", CULTURES)
        zone = st.selectbox(
            "Zone",
            ZONES,
            format_func=lambda z: {
                "PLAINE": "Plaine",
                "DEFAVORISEE_SIMPLE": "Zone défavorisée simple",
                "MONTAGNE": "Montagne"
            }[z]
        )

    with col2:
        surface_ha = st.number_input(
            "Surface (ha)", min_value=0.1, max_value=500.0, value=10.0, step=0.5
        )
        bio = st.checkbox("Exploitation en agriculture biologique")
        jeune_agri = st.checkbox("Jeune agriculteur")

    if st.button("Estimer l'aide", type="primary"):
        X_input = build_feature_vector(region, culture, zone, surface_ha, bio, jeune_agri, prep_info)
        X_scaled = scaler_X.transform(X_input)

        y_pred_scaled = model.predict(X_scaled, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()[0]

        st.success(f"💶 Montant estimé : **{y_pred:,.2f} €**".replace(",", " "))

        st.caption(
            "Estimation indicative basée sur un modèle entraîné sur des "
            "données synthétiques. Ne remplace pas le calcul officiel ASP/Telepac."
        )

        with st.expander("Détail des features envoyées au modèle"):
            st.dataframe(X_input.T.rename(columns={0: "valeur"}))

    st.divider()
    st.caption("Modèle : réseau de neurones (Keras MLP) entraîné via train_pac.py")


if __name__ == "__main__":
    main()