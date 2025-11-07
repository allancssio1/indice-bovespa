"""
Pacote de Machine Learning para Predição do Índice Bovespa

Módulos disponíveis:
- preprocessing: Pré-processamento e feature engineering
- model_training: Treinamento de modelos (Random Forest e LSTM)
- model_evaluation: Avaliação e métricas de desempenho
- pipeline: Pipeline completo end-to-end
"""

__version__ = "1.0.0"
__author__ = "ML Bovespa Team"

from .preprocessing import DataPreprocessor, preprocess_pipeline
from .model_training import RandomForestModel, LSTMModel, train_models
from .model_evaluation import ModelEvaluator, compare_models
from .pipeline import BovespaPredictionPipeline

__all__ = [
    'DataPreprocessor',
    'preprocess_pipeline',
    'RandomForestModel',
    'LSTMModel',
    'train_models',
    'ModelEvaluator',
    'compare_models',
    'BovespaPredictionPipeline'
]
