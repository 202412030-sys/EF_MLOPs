import sys
import os
import subprocess

# ============================================================
# REENTRENAMIENTO AUTOMÁTICO CUANDO HAY DRIFT
# ============================================================

def run_retraining(drift_flag_path, train_csv, test_csv, modelos_dir):
    print("\n===== VERIFICANDO NECESIDAD DE REENTRENAMIENTO =====")

    # Leer flag de drift
    with open(drift_flag_path, "r") as f:
        drift_value = f.read().strip()

    print(f"[INFO] Estado de drift: {drift_value}")

    # Carpeta que DVC exige como output
    output_dir = "Modelos_reentrenados"
    os.makedirs(output_dir, exist_ok=True)

    # ======================================================
    # CASO 1: NO HAY DRIFT  (drift_flag == "0")
    # ======================================================
    if drift_value == "0":
        print("[INFO] No hay drift significativo. No se realizará reentrenamiento.")
        
        marker = os.path.join(output_dir, "no_retraining_needed.txt")
        with open(marker, "w") as f:
            f.write("No se realizó reentrenamiento debido a drift = 0\n")

        print(f"[INFO] Marcador creado en: {marker}")
        return

    # ======================================================
    # CASO 2: HAY DRIFT  (drift_flag == "1")
    # ======================================================
    print("[ALERTA] Drift detectado. Ejecutando reentrenamiento con HPO...")

    # Ejecutar script de entrenamiento con HPO
    cmd = [
        sys.executable,
        "Codigos/hpo-training.py",
        train_csv,
        test_csv,
        output_dir
    ]

    print("[INFO] Ejecutando comando:")
    print(" ".join(cmd))

    subprocess.run(cmd, check=True)

    print(f"[INFO] Reentrenamiento finalizado. Nuevos modelos en {output_dir}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise ValueError(
            "Uso esperado:\n"
            "python reentrenamiento.py <drift_flag.txt> <train.csv> <test.csv> <Modelos>"
        )

    drift_flag = sys.argv[1]
    train_csv = sys.argv[2]
    test_csv = sys.argv[3]
    modelos_dir = sys.argv[4]  # No se usa, pero DVC lo exige

    run_retraining(drift_flag, train_csv, test_csv, modelos_dir)