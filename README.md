# Proyecto MLOps: Entrenamiento, Inferencia, Monitoreo y Reentrenamiento Automático

Este proyecto implementa un pipeline MLOps End-to-End utilizando
**Python, DVC, Evidently, AutoML (HPO), MLflow y Docker** para
automatizar todo el ciclo de vida del modelo.

Incluye:

1.  Preprocesamiento estandarizado
2.  Entrenamiento con búsqueda de hiperparámetros (HPO)
3.  Generación automática de inferencia sobre nuevos datos
4.  Monitoreo de Data Drift
5.  Reentrenamiento automático condicionado a drift_flag
6.  Postprocesamiento orientado a valor de negocio
7.  Versionado de artefactos y datasets
8.  Ejecución reproducible a través de DVC

## Arquitectura del Proyecto

raw_data → preprocess → train_hpo → inference_prep → monitor_drift →
reentrenamiento → postprocessing → output_final.csv

## Estructura del Repositorio

project/
│
├── Codigos/
│ ├── preprocessing.py
│ ├── hpo-training.py
│ ├── inference.py
│ ├── postprocessing.py
│ ├── monitor_drift.py
│ └── reentrenamiento.py
│
├── Data/
│ ├── raw_data/
│ ├── procesada/
│ ├── drift/
│ └── inference_output/
│
├── Modelos/
├── Modelos_reentrenados/
├── dvc.yaml
├── dvc.lock
├── requirements.txt
└── README.md

## Instalación

python -m venv .venv source .venv/Scripts/activate pip install --upgrade
pip pip install -r requirements.txt

## Ejecución del Pipeline

dvc repro

## MLflow Tracking

mlflow ui --port 5000 Abrir: http://127.0.0.1:5000

## Docker

docker build -t mlops-final . docker run --rm -it mlops-final

