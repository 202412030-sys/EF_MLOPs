# ===============================================================
# HPO TRAINING ULTRA OPTIMIZADO – CPU ONLY – 16GB RAM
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
# CONFIG GLOBAL
# ===============================================================

CPU_CORES = max(1, int(psutil.cpu_count(logical=False) * 0.9))

N_TRIALS = {
    "xgb": 20,
    "lgbm": 20,
    "catb": 15
}

HPO_SAMPLE_FRAC = 0.5   # 50% solo para HPO
RANDOM_STATE = 123

# ===============================================================
# PREPROCESS (FAST & MEMORY SAFE)
# ===============================================================

def preprocess_dataframe(df):
    df = df.select_dtypes(include=[np.number]).copy()

    target = df.columns[0]
    df[target] = df[target].astype("int8")

    for col in df.columns:
        if col != target:
            df[col] = df[col].astype("float32")

    return df.fillna(0).round(3)

# ===============================================================
# SUBSAMPLE SOLO PARA HPO
# ===============================================================

def subsample_for_hpo(X, y, frac=0.5, seed=123):
    idx = X.sample(frac=frac, random_state=seed).index
    return X.loc[idx], y.loc[idx]

# ===============================================================
# SAVE CHAMPION
# ===============================================================

def save_champion(model, meta, path):
    os.makedirs(path, exist_ok=True)

    with open(os.path.join(path, "model.pkl"), "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(path, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=4)

# ===============================================================
# OBJECTIVE (OPTUNA + EARLY STOPPING)
# ===============================================================

def objective(trial, model_name, X_train, y_train, X_val, y_val):

    # -------------------------
    # XGBOOST (CPU HIST)
    # -------------------------
    if model_name == "xgb":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 400),
            "max_depth": trial.suggest_int("max_depth", 4, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12),
            "subsample": trial.suggest_float("subsample", 0.75, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.75, 1.0),
            "tree_method": "hist",
            "max_bin": 128,
            "n_jobs": CPU_CORES,
            "eval_metric": "auc",
            "verbosity": 0
        }

        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=30,
            verbose=False
        )

    # -------------------------
    # LIGHTGBM (GOSS – CPU OK)
    # -------------------------
    elif model_name == "lgbm":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 400),
            "num_leaves": trial.suggest_int("num_leaves", 32, 96),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.75, 1.0),
            "boosting_type": "goss",
            "subsample": 1.0,
            "force_row_wise": True,
            "n_jobs": CPU_CORES
        }

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(30, verbose=False)]
        )

    # -------------------------
    # CATBOOST (CPU)
    # -------------------------
    else:
        params = {
            "iterations": trial.suggest_int("iterations", 300, 500),
            "depth": trial.suggest_int("depth", 5, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.12),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2, 8),
            "loss_function": "Logloss",
            "thread_count": CPU_CORES,
            "verbose": False
        }

        model = catb.CatBoostClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=30
        )

    preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, preds)

    with mlflow.start_run(nested=True, run_name=f"{model_name}_trial_{trial.number}"):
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

    X_train_full = train.drop(columns=[target])
    y_train_full = train[target]

    X_val = test.drop(columns=[target])
    y_val = test[target]

    # -------------------------
    # SUBSAMPLE SOLO PARA HPO
    # -------------------------
    X_train_hpo, y_train_hpo = subsample_for_hpo(
        X_train_full, y_train_full,
        frac=HPO_SAMPLE_FRAC,
        seed=RANDOM_STATE
    )

    best_auc = -1.0
    best_model = None
    best_meta = {}

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=3,
        n_warmup_steps=5
    )

    with mlflow.start_run(run_name="HPO_MASTER_RUN"):

        for model_name in ["xgb", "lgbm", "catb"]:

            study = optuna.create_study(
                direction="maximize",
                pruner=pruner
            )

            study.optimize(
                lambda t: objective(
                    t, model_name,
                    X_train_hpo, y_train_hpo,
                    X_val, y_val
                ),
                n_trials=N_TRIALS[model_name],
                n_jobs=1
            )

            best_params = study.best_params

            # -------------------------
            # ENTRENAMIENTO FINAL (100%)
            # -------------------------
            if model_name == "xgb":
                model = xgb.XGBClassifier(
                    **best_params,
                    tree_method="hist",
                    eval_metric="auc",
                    n_jobs=CPU_CORES
                )
            elif model_name == "lgbm":
                model = lgb.LGBMClassifier(
                    **best_params,
                    force_row_wise=True,
                    n_jobs=CPU_CORES
                )
            else:
                model = catb.CatBoostClassifier(
                    **best_params,
                    thread_count=CPU_CORES,
                    verbose=False
                )

            model.fit(X_train_full, y_train_full)
            auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

            if auc > best_auc:
                best_auc = auc
                best_model = model
                best_meta = {
                    "model": model_name,
                    "auc": float(auc),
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
