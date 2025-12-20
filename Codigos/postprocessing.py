import sys
import os
import pandas as pd
import numpy as np


# ============================================================
# 1. Reglas de Postprocesamiento
# ============================================================

def compute_business_value(df):
    """
    Calcula el valor de negocio final:
    Output = Prop_compra * Prop_contacto * log(monto)
    """

    # Validaciones iniciales
    required_cols = ["prop_compra", "prop_contacto", "monto"]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"ERROR: Falta la columna obligatoria '{col}' en el input del postprocessing.")

    # Imputaciones
    df["prop_contacto"] = df["prop_contacto"].fillna(0)
    df["monto"] = df["monto"].replace([0, np.nan], 1)  # evitar log(0)

    # Aplicación de la fórmula
    df["business_value"] = (
        df["prop_compra"] *
        df["prop_contacto"] *
        np.log(df["monto"])
    )

    return df


# ============================================================
# 2. Pipeline de Postprocesamiento
# ============================================================

def run_postprocessing(score_path, post_vars_path, output_path):

    print("\n===== INICIO DE POST-PROCESSING =====")

    # -------------------------------------
    # Cargar score del modelo
    # -------------------------------------
    print("[INFO] Cargando score de inferencia...")
    score_df = pd.read_csv(score_path)

    # -------------------------------------
    # Cargar variables de postprocesamiento (las que vienen del prep.py)
    # -------------------------------------
    print("[INFO] Cargando variables adicionales...")
    post_vars_df = pd.read_csv(post_vars_path)

    # Asegurar clave para merge
    if "key_value" not in score_df.columns or "key_value" not in post_vars_df.columns:
        raise ValueError("ERROR: Ambos archivos deben contener la columna 'key_value' para unirlos.")

    # -------------------------------------
    # Unir score + variables del prep
    # -------------------------------------
    print("[INFO] Uniendo datasets por key_value...")
    df = score_df.merge(post_vars_df, on="key_value", how="left")

    # -------------------------------------
    # Aplicar reglas de negocio
    # -------------------------------------
    print("[INFO] Calculando Business Value...")
    df = compute_business_value(df)

    # -------------------------------------
    # Guardar resultados
    # -------------------------------------
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"[INFO] Archivo final generado en: {output_path}")
    print("===== FIN DE POST-PROCESSING =====")


# ============================================================
# 3. Main para DVC
# ============================================================

if __name__ == "__main__":
    """
    Ejecución desde DVC o terminal:
    
    python Codigos/postprocessing.py \
            Data/inference_output/score.csv \
            Data/procesada/post_vars.csv \
            Data/inference_output/output_final.csv
    """

    if len(sys.argv) != 4:
        raise ValueError("Uso: python postprocessing.py <score.csv> <post_vars.csv> <output.csv>")

    score_path = sys.argv[1]
    post_vars_path = sys.argv[2]
    output_path = sys.argv[3]

    run_postprocessing(score_path, post_vars_path, output_path)
