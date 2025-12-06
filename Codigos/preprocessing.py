import os
import glob
import numpy as np
import pandas as pd
import dask.dataframe as dd
from sklearn.model_selection import train_test_split

# ============================================================
# LEER DATA RAW
# ============================================================

def read_rawdata(type_work, period=""):
    DIR_RAWDATA = os.path.join("Data", "raw_data")

    if type_work == "training":
        csv_files = glob.glob(os.path.join(DIR_RAWDATA, "*.csv"))
        df_list = []
        for f in csv_files:
            try:
                print(f"[INFO] Cargando: {f}")
                df_list.append(pd.read_csv(f))
            except Exception as e:
                print(f"[ERROR] No se pudo leer {f}: {e}")

        if df_list:
            df = pd.concat(df_list, ignore_index=True)
        else:
            print("[WARNING] No se encontraron CSV en raw_data.")
            return pd.DataFrame()

    else:  # inference
        try:
            f = glob.glob(os.path.join(DIR_RAWDATA, f"p{period}_extrac.csv"))[0]
            df = pd.read_csv(f)
            print("[INFO] Archivo de inferencia encontrado.")
        except:
            print("[WARNING] No CSV encontrado, intentando parquet...")
            try:
                df = dd.read_parquet(os.path.join(DIR_RAWDATA, "*.parquet")).compute()
            except Exception as e:
                print("[ERROR] Parquet también falló:", e)
                df = pd.DataFrame()

    return df


# ============================================================
# PROCESAMIENTO DE VARIABLES PARA EL MODELO
# ============================================================

def process_vars(df):

    df = df.replace(['', 'null', 'None'], np.nan)

    # VARIABLES NUMERICAS A IMPUTAR
    variables_numericas = [
        'nro_producto_6m','prom_uso_tc_rccsf3m','ctd_sms_received',
        'max_usotcribksf06m','ctd_camptot06m','dsv_svppallsf06m'
    ]

    for col in variables_numericas:
        df[col] = df[col].fillna(-9999999).astype("float32")

    # CATEGÓRICA CONTROLADA
    df['ent_1erlntcrallsfm01'] = df['ent_1erlntcrallsfm01'].fillna("SV")
    df.loc[~df['ent_1erlntcrallsfm01'].isin(["INTERBANK"]), 'ent_1erlntcrallsfm01'] = "OTRO"

    df = pd.get_dummies(df, columns=['ent_1erlntcrallsfm01'])

    # ------------------------------------------------------------
    #  NO ELIMINAR: prob_value_contact, monto
    #  Porque se necesitan para el postprocessing y la inferencia
    # ------------------------------------------------------------

    columnas_eliminar = [
        "partition",
        "key_value",
        "codunicocli",
        "grp_campecs06m",
        "fch_creacion"
    ]

    for col in columnas_eliminar:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Eliminar columnas tipo object no válidas
    object_cols = df.select_dtypes(include=["object"]).columns
    if len(object_cols) > 0:
        print(f"[WARNING] Eliminando columnas tipo object: {list(object_cols)}")
        df = df.drop(columns=object_cols)

    return df


# ============================================================
# GUARDAR TRAIN / TEST
# ============================================================

def save_train_test(df):
    os.makedirs("Data/procesada", exist_ok=True)

    if "target" not in df.columns:
        raise ValueError("ERROR: No existe columna 'target'.")

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=123
    )

    pd.concat([y_train, X_train], axis=1).to_csv("Data/procesada/train.csv", index=False)
    pd.concat([y_test, X_test], axis=1).to_csv("Data/procesada/test.csv", index=False)


def main():
    df = read_rawdata(type_work="training")
    df = process_vars(df)
    save_train_test(df)


if __name__ == "__main__":
    main()
