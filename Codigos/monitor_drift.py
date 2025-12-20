import sys
import os
import pandas as pd

from evidently.report import Report
from evidently.metrics import DataDriftTable


# ============================================================
# 1. Función principal de monitoreo
# ============================================================

def monitor_drift(train_path, inference_path, html_output, json_output, flag_output):
    print("\n===== INICIANDO MONITOREO DE DRIFT =====")

    # Cargar datasets
    print("[INFO] Cargando datasets...")
    df_train = pd.read_csv(train_path)
    df_inf = pd.read_csv(inference_path)

    # Asegurar mismas columnas
    common_cols = [c for c in df_train.columns if c in df_inf.columns]
    df_train = df_train[common_cols]
    df_inf = df_inf[common_cols]

    print(f"[INFO] Columnas comparadas: {len(common_cols)}")

    # ========================================================
    # Construir reporte de Evidently
    # ========================================================
    report = Report(metrics=[
        DataDriftTable()
    ])

    report.run(reference_data=df_train, current_data=df_inf)

    # Guardar reporte HTML
    os.makedirs(os.path.dirname(html_output), exist_ok=True)
    report.save_html(html_output)
    print(f"[INFO] Reporte HTML guardado en: {html_output}")

    # Guardar reporte JSON
    report.save_json(json_output)
    print(f"[INFO] Reporte JSON guardado en: {json_output}")

    # ========================================================
    # Extraer flag de drift
    # drift_detected = True / False
    # Evidently 0.4.x → output JSON
    # ========================================================
    report_json = report.as_dict()

    drift_flag = report_json["metrics"][0]["result"]["dataset_drift"]

    # Guardar archivo de bandera
    with open(flag_output, "w") as f:
        f.write("1" if drift_flag else "0")

    print(f"[INFO] Drift detectado: {drift_flag}")
    print(f"[INFO] Archivo bandera guardado en: {flag_output}")
    print("===== FIN DEL MONITOREO DE DRIFT =====\n")


# ============================================================
# 2. Ejecución CLI para DVC
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise ValueError(
            "Uso esperado:\n"
            "python monitor_drift.py <train.csv> <inference.csv> <report.html> <report.json> <drift_flag.txt>"
        )

    train_path = sys.argv[1]
    inference_path = sys.argv[2]
    html_output = sys.argv[3]
    json_output = sys.argv[4]
    flag_output = sys.argv[5]

    monitor_drift(train_path, inference_path, html_output, json_output, flag_output)