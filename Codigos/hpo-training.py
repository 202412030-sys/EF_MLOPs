# ===============================================================
# HPO TRAINING OPTIMIZADO – CPU ONLY – MLFLOW FULL LOGGING
# ===============================================================

from datetime import datetime
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import catboost as catb

from sklearn.metrics import roc_auc_score
import optuna
import pickle
import json
import os
import psutil
import mlflow
import mlflow.sklearn

# ===============================================================
# PREPROCESS
# ===============================================================

def preprocess_dataframe(df):
    df = df.select_dtypes(include=[np.number]).copy()
    return df.fillna(0).round(4)

# ===============================================================
# SAVE CHAMPION MODEL
# ===============================================================

def save_champion(model, meta, path):
    os.makedirs(path, exist_ok=True)

    with open(os.path.join(path, "model.pkl"), "wb") as f:
        pickle.dump(model, f)

    with open(os.path.join(path, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=4)

# ===============================================================
# OBJECTIVE FUNCTION (OPTUNA + MLFLOW NESTED RUNS)
# ===============================================================

def objective(trial, model_name, X_train, y_train, X_val, y_val):

    cpu_usable = max(1, int(psutil.cpu_count(logical=False) * 0.8))

    if model_name == "xgb":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "tree_method": "hist",
            "n_jobs": cpu_usable,
            "eval_metric": "auc",
            "verbosity": 0
        }
        model = xgb.XGBClassifier(**params)

    elif model_name == "lgbm":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "num_leaves": trial.suggest_int("num_leaves", 31, 128),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "n_jobs": cpu_usable
        }
        model = lgb.LGBMClassifier(**params)

    else:  # catboost
        params = {
            "iterations": trial.suggest_int("iterations", 200, 500),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
            "loss_function": "Logloss",
            "verbose": False
        }
        model = catb.CatBoostClassifier(**params)

    model.fit(X_train, y_train)
    preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, preds)

    # =========================
    # MLFLOW – RUN POR TRIAL
    # =========================
    with mlflow.start_run(
        nested=True,
        run_name=f"{model_name}_trial_{trial.number}"
    ):
        mlflow.log_params(params)
        mlflow.log_metric("auc", auc)

    return auc

# ===============================================================
# MAIN
# ===============================================================

def main(train_path, test_path, output_dir):

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("MLOps_HPO_Experiment")

    train = preprocess_dataframe(pd.read_csv(train_path))
    test = preprocess_dataframe(pd.read_csv(test_path))

    target = train.columns[0]

    X_train = train.drop(columns=[target])
    y_train = train[target]
    X_val = test.drop(columns=[target])
    y_val = test[target]

    models = ["xgb", "lgbm", "catb"]

    best_auc = -1.0
    best_model = None
    best_meta = {}

    # =========================
    # RUN MAESTRO
    # =========================
    with mlflow.start_run(run_name="HPO_MASTER_RUN"):

        for model_name in models:

            study = optuna.create_study(direction="maximize")
            study.optimize(
                lambda t: objective(t, model_name, X_train, y_train, X_val, y_val),
                n_trials=30,
                n_jobs=1  # IMPORTANTE: Optuna secuencial
            )

            best_params = study.best_params

            if model_name == "xgb":
                model = xgb.XGBClassifier(
                    **best_params,
                    tree_method="hist",
                    eval_metric="auc",
                    verbosity=0
                )
            elif model_name == "lgbm":
                model = lgb.LGBMClassifier(**best_params)
            else:
                model = catb.CatBoostClassifier(**best_params, verbose=False)

            model.fit(X_train, y_train)
            auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

            if auc > best_auc:
                best_auc = auc
                best_model = model
                best_meta = {
                    "model": model_name,
                    "auc": auc,
                    "params": best_params,
                    "timestamp": datetime.now().isoformat()
                }

        mlflow.log_metric("best_auc", best_auc)
        save_champion(best_model, best_meta, output_dir)

    print(f"[OK] Modelo campeón: {best_meta['model']} | AUC={best_auc:.4f}")

# ===============================================================
# ENTRYPOINT
# ===============================================================

if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2], sys.argv[3])
