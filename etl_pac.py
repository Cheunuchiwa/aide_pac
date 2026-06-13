# -*- coding: utf-8 -*-
"""
Created on Sat Jun 13 11:39:34 2026

@author: cheun
"""

"""
Pipeline ETL (Extract + Transform, sans Load) pour le projet
de prédiction des aides PAC par réseau de neurones.

Étapes :
  1. EXTRACT : récupération des fichiers bruts (RPG, historique aides,
     statistiques paiements PAC) depuis data.gouv.fr
  2. TRANSFORM : nettoyage, normalisation, encodage, jointures et
     construction du dataset final prêt pour l'entraînement (features + target)

La phase LOAD (écriture en base de données / data warehouse) est
volontairement omise. Le résultat de la transformation est conservé
en mémoire (DataFrame pandas) et peut être exporté en CSV si besoin
pour inspection, mais aucune écriture vers un système cible n'est faite.
"""

import os
import time
import requests
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RAW_DIR = "data_pac/raw"
os.makedirs(RAW_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (PAC-ML-Project)"}


# ===========================================================================
# 1. EXTRACT
# ===========================================================================

def download_file(url, filename, chunk_size=1024 * 1024):
    """Télécharge un fichier brut dans RAW_DIR."""
    filepath = os.path.join(RAW_DIR, filename)
    if os.path.exists(filepath):
        print(f"[SKIP] {filename} déjà présent")
        return filepath

    print(f"[DOWNLOAD] {filename} <- {url}")
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(filepath, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
        print(f"[OK] {filename}")
    except Exception as e:
        print(f"[ERREUR] {filename}: {e}")
        return None
    return filepath


def get_dataset_resources(dataset_id_or_slug):
    """Liste les ressources (fichiers) d'un dataset data.gouv.fr."""
    url = f"https://www.data.gouv.fr/api/1/datasets/{dataset_id_or_slug}/"
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    data = r.json()
    resources = []
    for res in data.get("resources", []):
        resources.append({
            "title": res.get("title"),
            "format": (res.get("format") or "").lower(),
            "url": res.get("url"),
        })
    return resources


def extract_rpg():
    """Récupère les ressources CSV du RPG (référentiels, codes cultures, etc.)."""
    print("\n=== EXTRACT: RPG ===")
    files = []
    try:
        resources = get_dataset_resources("rpg")
    except Exception as e:
        print(f"Erreur RPG: {e}")
        return files

    for res in resources:
        if res["format"] == "csv" and res["url"]:
            fname = f"rpg_{res['title'][:50]}.csv".replace(" ", "_").replace("/", "_")
            path = download_file(res["url"], fname)
            if path:
                files.append(path)
    return files


def extract_historique_aides():
    """Récupère l'historique des aides PAC par bénéficiaire (2010-2012)."""
    print("\n=== EXTRACT: Historique aides bénéficiaires ===")
    files = []
    try:
        resources = get_dataset_resources("aides-percus-par-les-beneficiaires-au-titre-de-la-pac-1")
        for res in resources:
            if res["url"]:
                fmt = res["format"] or "bin"
                fname = f"aides_pac_beneficiaires_2010_2012.{fmt}"
                path = download_file(res["url"], fname)
                if path:
                    files.append(path)
    except Exception as e:
        print(f"Erreur historique aides: {e}")
    return files


def extract_all():
    """Lance l'extraction de toutes les sources et retourne un dict de chemins."""
    return {
        "rpg_files": extract_rpg(),
        "historique_aides_files": extract_historique_aides(),
    }


# ===========================================================================
# 2. TRANSFORM
# ===========================================================================

# Barème simplifié des aides PAC par hectare (€/ha), à ajuster avec les
# valeurs officielles réelles (paiement de base + écorégime + redistributif
# + aides couplées selon culture). Valeurs indicatives 2023.
BAREME_PAR_CULTURE = {
    "BLE":      280,
    "MAIS":     270,
    "ORGE":     270,
    "COLZA":    275,
    "TOURNESOL": 270,
    "PRAIRIE":  220,
    "VIGNE":    180,
    "LEGUMES":  260,
    "AUTRE":    250,
}

BONUS_BIO = 1.15           # majoration si exploitation en bio
BONUS_JEUNE_AGRI = 1.10    # majoration jeune agriculteur
ZONE_DEFAVORISEE_BONUS = {  # majoration ICHN selon zone
    "PLAINE": 1.0,
    "DEFAVORISEE_SIMPLE": 1.08,
    "MONTAGNE": 1.20,
}


def clean_rpg(rpg_files):
    """
    Nettoie et concatène les fichiers RPG / référentiels de cultures.
    Retourne un DataFrame avec au minimum : code_culture, libelle_culture.
    Si aucun fichier exploitable n'est trouvé, génère un référentiel minimal.
    """
    print("\n=== TRANSFORM: clean_rpg ===")
    dfs = []
    for f in rpg_files:
        try:
            df = pd.read_csv(f, sep=None, engine="python", encoding="utf-8", on_bad_lines="skip")
            df.columns = [c.strip().lower() for c in df.columns]
            dfs.append(df)
            print(f"  - chargé {f} ({df.shape[0]} lignes, colonnes: {list(df.columns)[:6]}...)")
        except Exception as e:
            print(f"  - impossible de lire {f}: {e}")

    if dfs:
        ref = pd.concat(dfs, ignore_index=True, sort=False)
    else:
        print("  - aucun référentiel RPG exploitable, génération d'un référentiel minimal")
        ref = pd.DataFrame({
            "code_culture": list(BAREME_PAR_CULTURE.keys()),
            "libelle_culture": list(BAREME_PAR_CULTURE.keys()),
        })
    return ref


def clean_historique_aides(files):
    """
    Nettoie le fichier historique des aides par bénéficiaire (2010-2012).
    Standardise les noms de colonnes et types.
    """
    print("\n=== TRANSFORM: clean_historique_aides ===")
    dfs = []
    for f in files:
        try:
            if f.endswith(".csv"):
                df = pd.read_csv(f, sep=None, engine="python", encoding="utf-8",
                                  on_bad_lines="skip", low_memory=False)
            else:
                print(f"  - format non géré pour {f}, ignoré")
                continue
            df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
            dfs.append(df)
            print(f"  - chargé {f} ({df.shape[0]} lignes)")
        except Exception as e:
            print(f"  - impossible de lire {f}: {e}")

    if not dfs:
        print("  - aucun historique exploitable")
        return pd.DataFrame()

    hist = pd.concat(dfs, ignore_index=True, sort=False)

    # Tentative de standardisation des colonnes montant
    montant_cols = [c for c in hist.columns if "montant" in c]
    for c in montant_cols:
        hist[c] = (
            hist[c].astype(str)
            .str.replace(" ", "", regex=False)
            .str.replace(",", ".", regex=False)
        )
        hist[c] = pd.to_numeric(hist[c], errors="coerce")

    return hist


def generate_synthetic_dataset(n_samples=20000, seed=42):
    """
    Génère un jeu de données synthétique de parcelles/exploitations
    cohérent avec la structure attendue, utile en l'absence de données
    nominatives récentes (anonymisation RGPD des montants individuels).

    Colonnes :
      - exploitation_id
      - region
      - code_culture
      - surface_ha
      - bio (0/1)
      - jeune_agriculteur (0/1)
      - zone (PLAINE / DEFAVORISEE_SIMPLE / MONTAGNE)
      - annee
      - montant_aide_eur (target, calculée via barème + bruit)
    """
    print("\n=== TRANSFORM: generate_synthetic_dataset ===")
    rng = np.random.default_rng(seed)

    regions = ["Bretagne", "Nouvelle-Aquitaine", "Occitanie", "Normandie",
               "Hauts-de-France", "Auvergne-Rhone-Alpes", "Grand Est"]
    cultures = list(BAREME_PAR_CULTURE.keys())
    zones = list(ZONE_DEFAVORISEE_BONUS.keys())

    df = pd.DataFrame({
        "exploitation_id": rng.integers(100000, 999999, n_samples),
        "annee": rng.integers(2019, 2024, n_samples),
        "region": rng.choice(regions, n_samples),
        "code_culture": rng.choice(cultures, n_samples),
        "surface_ha": np.round(rng.gamma(shape=2.0, scale=8.0, size=n_samples), 2),
        "bio": rng.choice([0, 1], n_samples, p=[0.88, 0.12]),
        "jeune_agriculteur": rng.choice([0, 1], n_samples, p=[0.93, 0.07]),
        "zone": rng.choice(zones, n_samples, p=[0.55, 0.30, 0.15]),
    })

    # Calcul du montant théorique via barème + majorations + bruit
    taux_base = df["code_culture"].map(BAREME_PAR_CULTURE)
    zone_bonus = df["zone"].map(ZONE_DEFAVORISEE_BONUS)
    bio_bonus = np.where(df["bio"] == 1, BONUS_BIO, 1.0)
    jeune_bonus = np.where(df["jeune_agriculteur"] == 1, BONUS_JEUNE_AGRI, 1.0)

    montant_theorique = df["surface_ha"] * taux_base * zone_bonus * bio_bonus * jeune_bonus

    # Bruit pour simuler ajustements/contrôles administratifs (~ ±7%)
    bruit = rng.normal(loc=1.0, scale=0.07, size=n_samples)
    df["montant_aide_eur"] = np.round(montant_theorique * bruit, 2)

    print(f"  - {n_samples} lignes générées")
    return df


def build_feature_dataset(df):
    """
    Transformation finale : encodage des variables catégorielles,
    normalisation des variables numériques, séparation features/target.
    Retourne (X, y, preprocessing_info).
    """
    print("\n=== TRANSFORM: build_feature_dataset ===")

    df = df.copy()

    # One-hot encoding des variables catégorielles
    cat_cols = ["region", "code_culture", "zone"]
    df_encoded = pd.get_dummies(df, columns=cat_cols, prefix=cat_cols)

    # Normalisation min-max de la surface
    surface_min, surface_max = df_encoded["surface_ha"].min(), df_encoded["surface_ha"].max()
    df_encoded["surface_ha_norm"] = (
        (df_encoded["surface_ha"] - surface_min) / (surface_max - surface_min)
    )

    target_col = "montant_aide_eur"
    drop_cols = ["exploitation_id", "annee", "surface_ha", target_col]

    X = df_encoded.drop(columns=[c for c in drop_cols if c in df_encoded.columns])
    y = df_encoded[target_col]

    preprocessing_info = {
        "surface_min": surface_min,
        "surface_max": surface_max,
        "feature_columns": list(X.columns),
    }

    print(f"  - X shape: {X.shape}, y shape: {y.shape}")
    return X, y, preprocessing_info


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":
    # 1. EXTRACT
    extracted = extract_all()

    # 2. TRANSFORM
    rpg_ref = clean_rpg(extracted["rpg_files"])
    historique = clean_historique_aides(extracted["historique_aides_files"])

    # En l'absence de données nominatives récentes exploitables,
    # on génère un dataset synthétique structurellement réaliste
    synthetic = generate_synthetic_dataset(n_samples=20000)

    X, y, prep_info = build_feature_dataset(synthetic)

    print("\n=== Résumé pipeline ETL (Extract + Transform) ===")
    print(f"Référentiel RPG       : {rpg_ref.shape}")
    print(f"Historique aides      : {historique.shape}")
    print(f"Dataset synthétique   : {synthetic.shape}")
    print(f"Features (X)          : {X.shape}")
    print(f"Target (y)             : {y.shape}")
    print("\nAperçu X:")
    print(X.head())
    print("\nAperçu y:")
    print(y.head())
    X.to_csv(r"C:\Users\cheun\OneDrive\Documents\VPProjects\datasetX_final.csv", index=False)
    y.to_csv(r"C:\Users\cheun\OneDrive\Documents\VPProjects\datasetY_final.csv", index=False)
    # NB: phase LOAD volontairement omise.
    # X, y et prep_info sont disponibles en mémoire pour la suite
    # (entraînement du réseau de neurones).