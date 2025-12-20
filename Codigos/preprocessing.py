# ============================================================
# PREPROCESSING OPTIMIZADO – CPU ONLY – DVC FRIENDLY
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

# ============================================================
# VARIABLES
# ============================================================

NUMERIC_VARS = [
    'nro_producto_6m',
    'prom_uso_tc_rccsf3m',
    'ctd_sms_received',
    'max_usotcribksf06m',
    'ctd_camptot06m',
    'dsv_svppallsf06m'
]

DROP_COLS = [
    "partition",
    "key_value",
    "codunicocli",
    "grp_campecs06m",
    "fch_creacion"
]

CATEG_VAR = "ent_1erlntcrallsfm01"
VALID_CAT = ["INTERBANK"]

# ============================================================
# PREPROCESSING POR CHUNK
# ============================================================

def process_chunk(df):

    df = df.replace(['', 'null', 'None'], np.nan)

    for col in NUMERIC_VARS:
        if col in df.columns:
            df[col] = df[col].fillna(-9999999).astype("float32")

    if CATEG_VAR in df.columns:
        df[CATEG_VAR] = df[CATEG_VAR].fillna("SV")
        df.loc[~df[CATEG_VAR].isin(VALID_CAT), CATEG_VAR] = "OTRO"
        df = pd.get_dummies(df, columns=[CATEG_VAR], dtype="int8")

    for col in DROP_COLS:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    # Eliminar cualquier object restante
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

    first_write = True

    for csv_file in glob.glob(os.path.join(RAW_DIR, "*.csv")):
        print(f"[INFO] Procesando: {csv_file}")

        for chunk in pd.read_csv(csv_file, chunksize=CHUNK_SIZE):

            if "target" not in chunk.columns:
                raise ValueError("Falta columna target")

            chunk = process_chunk(chunk)

            X = chunk.drop(columns=["target"])
            y = chunk["target"].astype("int8")

            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=0.33,
                random_state=RANDOM_STATE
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
    print("[OK] Preprocessing finalizado correctamente")

if __name__ == "__main__":
    main()
