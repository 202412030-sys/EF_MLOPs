import sys
import os
import pandas as pd
import numpy as np
import pickle
import glob
import json
import time
import psutil
import mlflow

# ============================================================
# PREPROCESSING PARA INFERENCIA (INDEPENDIENTE DEL TRAIN)
# ============================================================

def process_vars_inference(df):

    df = df.replace(['', 'null', 'None'], np.nan)

    # VARIABLES NUMÉRICAS
    numeric_vars = [
        'nro_producto_6m',
        'prom_uso_tc_rccsf3m',
        'ctd_sms_received',
        'max_usotcribksf06m',
        'ctd_camptot06m',
        'dsv_svppallsf06m'
    ]

    for col in numeric_vars:
        if col in df.columns:
            df[col] = df[col].fillna(-9999999).astype("float32")

    # VARIABLE CATEGÓRICA CONTROLADA
    if "ent_1erlntcrallsfm01" in df.columns:
        df["ent_1erlntcrallsfm01"] = df["ent_1erlntcrallsfm01"].fillna("SV")
        df.loc[
            ~df["ent_1erlntcrallsfm01"].isin(["INTERBANK"]),
            "ent_1erlntcrallsfm01"
        ] = "OTRO"

        df = pd.get_dummies(
            df,
            columns=["ent_1erlntcrallsfm01"],
            dtype="int8"
        )

    # COLUMNAS A ELIMINAR (NO necesarias para el modelo)
    drop_cols = [
        "partition",
        "codunicocli",
        "grp_campecs06m",
        "fch_creacion"
    ]

    for col in drop_cols:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    # ELIMINAR OBJECTS RESTANTES
    obj_cols = df.select_dtypes(include=["object"]).columns
    if len(obj_cols) > 0:
        df.drop(columns=obj_cols, inplace=True)

    return df


# ============================================================
# OBTENER MODELO CAMPEÓN (ROBUSTO)
# ============================================================

def get_latest_model(model_dir):

    meta_files = glob.glob(
        os.path.join(model_dir, "**", "metadata.json"),
        recursive=True
    )

    if not meta_files:
        raise ValueError("ERROR: No se encontró metadata.json en Modelos/")

    latest_meta = max(meta_files, key=os.path.getmtime)

    with open(latest_meta) as f:
        meta = json.load(f)

    model_path = os.path.join(os.path.dirname(latest_meta), "model.pkl")

    if not os.path.exists(model_path):
        raise ValueError("ERROR: metadata.json existe pero no model.pkl")

    print(f"[INFO] Usando modelo campeón: {meta['model']} | AUC={meta['auc']:.4f}")
    return model_path


# ============================================================
# PIPELINE DE INFERENCIA
# ============================================================

def run_inference(input_dir, model_dir, out_vars, out_post, out_score):

    print("\n===== INICIO DE INFERENCIA =====")

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("MLOps_Inference")

    files = glob.glob(os.path.join(input_dir, "*.csv"))
    if not files:
        raise ValueError("ERROR: No hay CSV en Data/raw_data/")

    input_path = files[0]
    print(f"[INFO] Archivo de inferencia: {input_path}")

    # ------------------------------------------------------------
    # CARGAR MODELO
    # ------------------------------------------------------------

    model_path = get_latest_model(model_dir)
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    os.makedirs(os.path.dirname(out_vars), exist_ok=True)
    os.makedirs(os.path.dirname(out_post), exist_ok=True)
    os.makedirs(os.path.dirname(out_score), exist_ok=True)

    start_time = time.time()
    process = psutil.Process(os.getpid())

    with mlflow.start_run(run_name="inference_run"):

        df = pd.read_csv(input_path)
        print(f"[INFO] Data cruda cargada: {df.shape}")

        # ------------------------------------------------------------
        # VARIABLES NECESARIAS PARA POSTPROCESSING
        # ------------------------------------------------------------

        if "prob_value_contact" not in df.columns:
            raise ValueError("ERROR: falta columna prob_value_contact")

        if "monto" not in df.columns:
            raise ValueError("ERROR: falta columna monto")

        df["prop_contacto"] = df["prob_value_contact"].astype("float32")

        # ------------------------------------------------------------
        # PREPROCESAMIENTO PARA EL MODELO
        # ------------------------------------------------------------

        df_processed = process_vars_inference(df.copy())

        if "target" in df_processed.columns:
            df_processed = df_processed.drop(columns=["target"])

        # ------------------------------------------------------------
        # ALINEAR FEATURES CON EL MODELO
        # ------------------------------------------------------------

        if hasattr(model, "feature_names_in_"):
            expected_cols = list(model.feature_names_in_)
            for col in expected_cols:
                if col not in df_processed.columns:
                    df_processed[col] = 0
            df_model_input = df_processed[expected_cols]
        else:
            df_model_input = df_processed

        # ------------------------------------------------------------
        # PREDICCIÓN
        # ------------------------------------------------------------

        y_pred = model.predict_proba(df_model_input)[:, 1]

        df_score = pd.DataFrame({
            "key_value": df["key_value"]
            if "key_value" in df.columns
            else np.arange(len(df)),
            "prop_compra": y_pred.astype("float32")
        })

        df_post = df[["key_value", "prop_contacto", "monto"]].copy()

        # ------------------------------------------------------------
        # GUARDAR OUTPUTS
        # ------------------------------------------------------------

        df_model_input.to_csv(out_vars, index=False)
        df_post.to_csv(out_post, index=False)
        df_score.to_csv(out_score, index=False)

        elapsed = time.time() - start_time
        mem = process.memory_info().rss / 1024**3

        mlflow.log_metric("rows_scored", len(df_score))
        mlflow.log_metric("time_seconds", elapsed)
        mlflow.log_metric("memory_gb", mem)

    print(f"[OK] Inferencia completada en {elapsed:.2f}s | RAM usada: {mem:.2f}GB")
    print("===== FIN DE INFERENCIA =====")


# ============================================================
# MAIN PARA DVC
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 6:
        raise ValueError(
            "Uso esperado: python inference.py <input_dir> <model_dir> "
            "<vars_out.csv> <post_out.csv> <score_out.csv>"
        )

    run_inference(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        sys.argv[5]
    )
