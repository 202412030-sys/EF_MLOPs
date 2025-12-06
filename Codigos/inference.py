import sys
import os
import pandas as pd
import numpy as np
import pickle
import glob
from preprocessing import process_vars

# ============================================================
# 1. Obtener el último modelo campeón
# ============================================================

def get_latest_model(model_dir):
    folders = sorted(
        [f.path for f in os.scandir(model_dir) if f.is_dir()],
        reverse=True
    )

    if not folders:
        raise ValueError("ERROR: No hay modelos entrenados en Modelos/")

    latest_folder = folders[0]
    model_files = glob.glob(os.path.join(latest_folder, "*.pkl"))

    if len(model_files) == 0:
        raise ValueError("ERROR: No se encontró archivo .pkl en el último modelo.")

    print(f"[INFO] Usando modelo campeón: {model_files[0]}")
    return model_files[0]


# ============================================================
# 2. Pipeline de Inferencia
# ============================================================

def run_inference(input_dir, model_dir, out_vars, out_post, out_score):
    print("\n===== INICIO DE INFERENCIA =====")

    files = glob.glob(os.path.join(input_dir, "*.csv"))
    if not files:
        raise ValueError("ERROR: No hay CSV en Data/raw_data/")

    input_path = files[0]
    print(f"[INFO] Archivo de inferencia: {input_path}")

    df = pd.read_csv(input_path)
    print(f"[INFO] Data cruda cargada: {df.shape}")

    # ============================================================
    # CREAR prop_contacto = prob_value_contact
    # ============================================================

    if "prob_value_contact" not in df.columns:
        raise ValueError("ERROR: la columna prob_value_contact NO existe en raw_data")

    df["prop_contacto"] = df["prob_value_contact"] * 1.0

    # ============================================================
    # VALIDAR monto
    # ============================================================

    if "monto" not in df.columns:
        raise ValueError("ERROR: la columna monto no existe en raw_data")

    # ============================================================
    # PREPROCESAMIENTO PARA EL MODELO
    # ============================================================

    df_processed = process_vars(df.copy())

    if "target" in df_processed.columns:
        df_processed = df_processed.drop(columns=["target"])

    # ============================================================
    # CARGAR MODELO
    # ============================================================

    model_path = get_latest_model(model_dir)
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Normalizar columnas
    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
    else:
        expected_cols = df_processed.columns.tolist()

    for col in expected_cols:
        if col not in df_processed.columns:
            df_processed[col] = 0

    df_model_input = df_processed[expected_cols]

    # ============================================================
    # PREDICCIÓN
    # ============================================================

    y_pred = model.predict_proba(df_model_input)[:, 1]

    df_score = pd.DataFrame({
        "key_value": df["key_value"] if "key_value" in df.columns else np.arange(len(df)),
        "prop_compra": y_pred
    })

    # ============================================================
    # VARIABLES PARA POSTPROCESSING
    # ============================================================

    df_post = df[["key_value", "prop_contacto", "monto"]].copy()

    # ============================================================
    # GUARDAR OUTPUTS
    # ============================================================

    os.makedirs(os.path.dirname(out_vars), exist_ok=True)
    os.makedirs(os.path.dirname(out_post), exist_ok=True)
    os.makedirs(os.path.dirname(out_score), exist_ok=True)

    df_model_input.to_csv(out_vars, index=False)
    df_post.to_csv(out_post, index=False)
    df_score.to_csv(out_score, index=False)

    print(f"[INFO] Guardado inference_vars.csv en: {out_vars}")
    print(f"[INFO] Guardado inference_post.csv en: {out_post}")
    print(f"[INFO] Guardado inference_score.csv en: {out_score}")
    print("===== FIN DE INFERENCIA =====")
    

# ============================================================
# 3. Main para DVC
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 6:
        raise ValueError(
            "Uso esperado: python inference.py <input_dir> <model_dir> "
            "<vars_out.csv> <post_out.csv> <score_out.csv>"
        )

    input_dir = sys.argv[1]
    model_dir = sys.argv[2]
    out_vars = sys.argv[3]
    out_post = sys.argv[4]
    out_score = sys.argv[5]

    run_inference(input_dir, model_dir, out_vars, out_post, out_score)
