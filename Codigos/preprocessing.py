# ============================================================
# PREPROCESSING OPTIMIZADO – CPU ONLY – DVC FRIENDLY
# SCHEMA FIJO DESDE p1_extrac.csv
# ============================================================

import os
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIG
# ============================================================

RAW_DIR = os.path.join("Data", "raw_data")
OUT_DIR = os.path.join("Data", "procesada")
CHUNK_SIZE = 200_000
RANDOM_STATE = 123
SCHEMA_FILE = "p1_extrac.csv"   # CSV CANÓNICO

# ============================================================
# VARIABLES
# ============================================================

NUMERIC_VARS = [
    "nro_producto_6m",
    "prom_uso_tc_rccsf3m",
    "ctd_sms_received",
    "max_usotcribksf06m",
    "ctd_camptot06m",
    "dsv_svppallsfm06m" if "dsv_svppallsfm06m" else "dsv_svppallsf06m"
]

DROP_COLS = [
    "partition",
    "key_value",
    "codunicocli",
    "grp_campecs06m",
    "fch_creacion",
]

CATEG_VAR = "ent_1erlntcrallsfm01"
VALID_CAT = ["INTERBANK"]

# ============================================================
# UTILIDADES
# ============================================================

def sanitize_columns(df):
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.replace(r"[^\w]", "_", regex=True)
    )
    return df


def load_reference_schema():
    """Lee p1_extrac.csv y fija el schema base"""
    ref_path = os.path.join(RAW_DIR, SCHEMA_FILE)
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"No existe {SCHEMA_FILE} en raw_data")

    df_ref = pd.read_csv(ref_path, nrows=10)
    df_ref = sanitize_columns(df_ref)

    if "target" not in df_ref.columns:
        raise ValueError("El CSV de referencia debe contener 'target'")

    print(f"[INFO] Schema base cargado desde {SCHEMA_FILE}")
    return list(df_ref.columns)


# ============================================================
# PREPROCESSING POR CHUNK
# ============================================================

def process_chunk(df, reference_cols):

    df = sanitize_columns(df)
    df = df.replace(["", "null", "None"], np.nan)

    # --------------------------------------------------------
    # Mantener SOLO columnas del schema base
    # --------------------------------------------------------
    df = df[[c for c in df.columns if c in reference_cols]]

    # --------------------------------------------------------
    # Variables numéricas
    # --------------------------------------------------------
    for col in NUMERIC_VARS:
        if col in df.columns:
            df[col] = df[col].fillna(-9999999).astype("float32")

    # --------------------------------------------------------
    # Variable categórica controlada
    # --------------------------------------------------------
    if CATEG_VAR in df.columns:
        df[CATEG_VAR] = df[CATEG_VAR].fillna("SV")
        df.loc[~df[CATEG_VAR].isin(VALID_CAT), CATEG_VAR] = "OTRO"
        df = pd.get_dummies(df, columns=[CATEG_VAR], dtype="int8")

    # --------------------------------------------------------
    # Eliminar columnas innecesarias
    # --------------------------------------------------------
    for col in DROP_COLS:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    # --------------------------------------------------------
    # Eliminar objects restantes
    # --------------------------------------------------------
    obj_cols = df.select_dtypes(include=["object"]).columns
    if len(obj_cols) > 0:
        df.drop(columns=obj_cols, inplace=True)

    return df


# ============================================================
# PIPELINE TRAIN / TEST STREAMING
# ============================================================

def build_train_test():

    os.makedirs(OUT_DIR, exist_ok=True)

    train_out = os.path.join(OUT_DIR, "train.csv")
    test_out = os.path.join(OUT_DIR, "test.csv")

    reference_cols = load_reference_schema()
    first_write = True

    for csv_file in sorted(glob.glob(os.path.join(RAW_DIR, "*.csv"))):
        print(f"[INFO] Procesando: {csv_file}")

        for chunk in pd.read_csv(csv_file, chunksize=CHUNK_SIZE):

            if "target" not in chunk.columns:
                raise ValueError("ERROR: Falta columna 'target'")

            chunk = process_chunk(chunk, reference_cols)

            X = chunk.drop(columns=["target"])
            y = chunk["target"].astype("int8")

            if y.nunique() < 2:
                continue  # evita splits inválidos

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.33,
                random_state=RANDOM_STATE,
                stratify=y
            )

            train_df = pd.concat([y_train, X_train], axis=1)
            test_df = pd.concat([y_test, X_test], axis=1)

            train_df.to_csv(
                train_out,
                mode="w" if first_write else "a",
                header=first_write,
                index=False
            )

            test_df.to_csv(
                test_out,
                mode="w" if first_write else "a",
                header=first_write,
                index=False
            )

            first_write = False


# ============================================================
# MAIN
# ============================================================

def main():
    build_train_test()
    print("[OK] Preprocessing finalizado correctamente con schema fijo")

if __name__ == "__main__":
    main()
