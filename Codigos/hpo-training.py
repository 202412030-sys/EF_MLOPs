# Codigos/hpo-training.py

from datetime import datetime
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import catboost as catb

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

import pickle
import json
import os

import mlflow
import mlflow.sklearn


# ===============================================================
# CONFIGURACIÓN DE ESPACIOS DE BÚSQUEDA
# ===============================================================

xgb_param_grid = {
    "n_estimators": randint(100, 500),
    "learning_rate": uniform(0.01, 0.2),
    "max_depth": randint(3, 10),
    "subsample": uniform(0.7, 0.3),
    "colsample_bytree": uniform(0.7, 0.3)
}

lgbm_param_grid = {
    "n_estimators": randint(100, 500),
    "learning_rate": uniform(0.01, 0.2),
    "num_leaves": randint(20, 50),
    "max_depth": randint(3, 10),
    "subsample": uniform(0.7, 0.3),
    "colsample_bytree": uniform(0.7, 0.3),
}

catb_param_grid = {
    "iterations": randint(100, 500),
    "learning_rate": uniform(0.01, 0.2),
    "depth": randint(3, 10),
    "subsample": uniform(0.7, 0.3),
    "l2_leaf_reg": uniform(1, 10),
}


# ===============================================================
# PREPROCESAMIENTO FINAL
# ===============================================================

def preprocess_dataframe(df):
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                df[col] = df[col].astype(float)
            except:
                print(f"[WARNING] Eliminando columna no numérica: {col}")
                df = df.drop(columns=[col])
                continue

        elif df[col].dtype == "bool":
            df[col] = df[col].astype(int)

        elif df[col].dtype in ["int16", "int32", "int64"]:
            df[col] = df[col].astype(int)

        elif df[col].dtype in ["float16", "float32", "float64"]:
            df[col] = df[col].astype(float).round(4)

    return df


# ===============================================================
# GUARDAR MODELO + METADATA
# ===============================================================

def save_model(model, ml_name, performance, params, save_dir):

    model_path = f"{save_dir}/{ml_name}_model.pkl"
    meta_path = f"{save_dir}/{ml_name}_metadata.json"

    with open(model_path, "wb"):
        pickle.dump(model, open(model_path, "wb"))

    print(f"[INFO] Modelo guardado en: {model_path}")

    metadata = {
        "ml_name": ml_name,
        "performance": performance,
        "hyperparameters": params,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"[INFO] Metadata guardada en: {meta_path}")

    return model_path


# ===============================================================
# ENTRENAMIENTO + HPO + MLFLOW
# ===============================================================

def main(train_path, test_path, model_save_dir):

    # Configurar experimento MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("MLOps_Final_Experiment")

    folder = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = f"{model_save_dir}/{folder}"
    os.makedirs(save_dir, exist_ok=True)

    print(f"[INFO] Guardando modelos en: {save_dir}")

    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    train_df = preprocess_dataframe(train_df)
    test_df  = preprocess_dataframe(test_df)

    target_col = train_df.columns[0]

    y_train = train_df[target_col]
    X_train = train_df.drop(columns=[target_col])

    y_test = test_df[target_col]
    X_test = test_df.drop(columns=[target_col])

    # Alinear columnas
    for col in set(X_train.columns) - set(X_test.columns):
        X_test[col] = 0
    for col in set(X_test.columns) - set(X_train.columns):
        X_train[col] = 0
    X_test = X_test[X_train.columns]

    models = {
        "xgb": {"model": xgb.XGBClassifier(eval_metric="logloss"), "params": xgb_param_grid},
        "lgbm": {"model": lgb.LGBMClassifier(verbose=-1), "params": lgbm_param_grid},
        "catb": {"model": catb.CatBoostClassifier(verbose=0), "params": catb_param_grid},
    }

    best_auc = -1
    best_model_name = None
    best_model = None
    best_params = None
    best_perf = None


    # ===============================================================
    # LOOP POR MODELO: se loguea cada modelo en un run distinto
    # ===============================================================

    for ml_name, info in models.items():

        with mlflow.start_run(run_name=f"HPO_{ml_name}"):

            print(f"\n[INFO] Ejecutando HPO para {ml_name.upper()}...")

            search = RandomizedSearchCV(
                estimator=info["model"],
                param_distributions=info["params"],
                n_iter=12,
                scoring="roc_auc",
                cv=3,
                n_jobs=-1,
                random_state=42,
                verbose=1
            )

            search.fit(X_train, y_train)

            model = search.best_estimator_

            # Evaluación
            y_pred = model.predict_proba(X_test)[:, 1]
            auc_test = roc_auc_score(y_test, y_pred)
            auc_cv   = search.best_score_

            print(f"[RESULT] {ml_name} AUC Test = {auc_test}")

            # Registrar en MLflow
            mlflow.log_param("model_name", ml_name)
            mlflow.log_params(search.best_params_)

            mlflow.log_metric("auc_test", auc_test)
            mlflow.log_metric("auc_cv", auc_cv)

            # Registrar modelo como artefacto
            mlflow.sklearn.log_model(model, artifact_path=f"{ml_name}_model")

            # Evaluación para "campeón"
            if auc_test > best_auc:
                best_auc = auc_test
                best_model_name = ml_name
                best_model = model
                best_params = search.best_params_
                best_perf = {"auc_test": auc_test, "auc_cv": auc_cv}


    # ===============================================================
    # GUARDAR EL MODELO CAMPEÓN
    # ===============================================================

    model_path = save_model(best_model, best_model_name, best_perf, best_params, save_dir)

    print(f"\n[FINAL] Modelo campeón: {best_model_name.upper()} con AUC={best_auc:.4f}")

    return model_path


# ===============================================================
# MAIN ENTRY
# ===============================================================

if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2], sys.argv[3])
