"""
Pipeline Completo de Machine Learning para Predição do Índice Bovespa

Este pipeline integra todas as etapas do projeto:
1. Especificação do problema
2. Leitura e limpeza dos dados
3. Pré-processamento e feature engineering
4. Treinamento de múltiplos modelos
5. Avaliação e comparação
6. Salvamento de resultados

O pipeline é completamente replicável e pode ser executado com novos dados
sem necessidade de modificação de código.
"""

import os
import sys
import pickle
import json
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Adicionar o diretório src ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Importar módulos do projeto
from preprocessing import DataPreprocessor
from model_training import RandomForestModel, LSTMModel
from model_evaluation import ModelEvaluator, compare_models


class BovespaPredictionPipeline:
    """
    Pipeline completo para predição do Índice Bovespa.

    Este pipeline automatiza todo o processo desde a leitura dos dados
    até a avaliação final dos modelos.
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        Inicializa o pipeline.

        Args:
            config: Dicionário com configurações do pipeline
        """
        # Configurações padrão
        self.config = {
            'data_path': '/home/allan-cassio/Desktop/estudos/mi-service/py/data/bovespa_data.csv',
            'output_dir': '/home/allan-cassio/Desktop/estudos/mi-service/py/output',
            'models_dir': '/home/allan-cassio/Desktop/estudos/mi-service/py/models',
            'test_size': 0.3,
            'random_state': 42,
            'tune_hyperparameters': False,
            'lstm_epochs': 100,
            'lstm_timesteps': 10,
            'save_visualizations': True
        }

        # Atualizar com configurações fornecidas
        if config:
            self.config.update(config)

        # Criar diretórios se não existirem
        os.makedirs(self.config['output_dir'], exist_ok=True)
        os.makedirs(self.config['models_dir'], exist_ok=True)

        # Atributos do pipeline
        self.preprocessor = None
        self.models = {}
        self.results = {}
        self.execution_time = {}

    def print_header(self, title: str, char: str = "=") -> None:
        """
        Imprime um cabeçalho formatado.

        Args:
            title: Título a ser exibido
            char: Caractere para a linha
        """
        width = 80
        print("\n" + char * width)
        print(f"{title:^{width}}")
        print(char * width)

    def step_1_problem_specification(self) -> None:
        """
        ETAPA 1: Especificação do Problema
        """
        self.print_header("ETAPA 1: ESPECIFICAÇÃO DO PROBLEMA")

        problem_spec = """
        📋 ESPECIFICAÇÃO DO PROBLEMA

        Objetivo:
        --------
        Desenvolver modelos de Machine Learning capazes de predizer a direção
        do Índice Bovespa (alta, queda ou estabilidade) com base em dados
        históricos e indicadores técnicos.

        Tipo de Problema:
        ----------------
        - Classificação Multiclasse (3 classes)
        - Série Temporal Financeira

        Classes:
        --------
        - Alta (1): Quando o índice sobe acima de um threshold
        - Estável (0): Quando o índice permanece relativamente estável
        - Queda (-1): Quando o índice cai abaixo de um threshold

        Modelos Implementados:
        ---------------------
        1. Random Forest Classifier
           - Ensemble de árvores de decisão
           - Robusto a outliers
           - Fornece importância das features

        2. LSTM (Long Short-Term Memory)
           - Rede neural recorrente
           - Especializada em séries temporais
           - Captura dependências de longo prazo

        Métrica Principal:
        -----------------
        F1-Score (weighted average)

        Justificativa: Equilibra precisão e recall, adequado para classes
        potencialmente desbalanceadas.

        Métricas Complementares:
        -----------------------
        - Acurácia
        - Precisão
        - Recall
        - Matriz de Confusão
        """

        print(problem_spec)

        # Salvar especificação
        spec_path = f"{self.config['output_dir']}/problem_specification.txt"
        with open(spec_path, 'w', encoding='utf-8') as f:
            f.write(problem_spec)

        print(f"\n💾 Especificação salva em: {spec_path}")

    def step_2_load_and_clean_data(self) -> pd.DataFrame:
        """
        ETAPA 2: Leitura e Limpeza dos Dados

        Returns:
            DataFrame limpo
        """
        self.print_header("ETAPA 2: LEITURA E LIMPEZA DOS DADOS")

        start_time = datetime.now()

        # Inicializar preprocessador
        self.preprocessor = DataPreprocessor()

        # Carregar dados
        df = self.preprocessor.load_data(self.config['data_path'])

        # Limpar dados
        df_clean = self.preprocessor.clean_data(df)

        self.execution_time['data_cleaning'] = (datetime.now() - start_time).total_seconds()

        return df_clean

    def step_3_preprocessing(self, df: pd.DataFrame) -> tuple:
        """
        ETAPA 3: Pré-processamento e Feature Engineering

        Args:
            df: DataFrame limpo

        Returns:
            X_train, X_test, y_train, y_test
        """
        self.print_header("ETAPA 3: PRÉ-PROCESSAMENTO E FEATURE ENGINEERING")

        start_time = datetime.now()

        # Criar features
        df_features = self.preprocessor.create_features(df)

        # Selecionar features
        df_selected = self.preprocessor.select_features(df_features, method='correlation')

        # Normalizar dados
        df_normalized = self.preprocessor.normalize_data(df_selected, fit=True)

        # Dividir em treino e teste
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(
            df_normalized,
            test_size=self.config['test_size']
        )

        # Salvar dados processados
        preprocessed_path = f"{self.config['output_dir']}/preprocessed_data.pkl"
        with open(preprocessed_path, 'wb') as f:
            pickle.dump({
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test,
                'preprocessor': self.preprocessor
            }, f)

        print(f"\n💾 Dados processados salvos em: {preprocessed_path}")

        self.execution_time['preprocessing'] = (datetime.now() - start_time).total_seconds()

        return X_train, X_test, y_train, y_test

    def step_4_train_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        ETAPA 4: Treinamento dos Modelos

        Args:
            X_train, y_train, X_test, y_test: Dados de treino e teste

        Returns:
            Dicionário com modelos treinados
        """
        self.print_header("ETAPA 4: TREINAMENTO DOS MODELOS")

        models = {}

        # ==================== MODELO 1: RANDOM FOREST ====================
        print("\n" + "=" * 70)
        print("🌲 TREINANDO MODELO 1: Random Forest")
        print("=" * 70)

        start_time = datetime.now()

        rf_model = RandomForestModel(random_state=self.config['random_state'])
        rf_model.train(
            X_train, y_train,
            tune_hyperparameters=self.config['tune_hyperparameters']
        )
        rf_model.save_model(f"{self.config['models_dir']}/random_forest_model.pkl")

        models['Random Forest'] = rf_model
        self.execution_time['rf_training'] = (datetime.now() - start_time).total_seconds()

        # ==================== MODELO 2: LSTM ====================
        print("\n" + "=" * 70)
        print("🧠 TREINANDO MODELO 2: LSTM")
        print("=" * 70)

        start_time = datetime.now()

        lstm_model = LSTMModel(
            input_shape=(self.config['lstm_timesteps'], X_train.shape[1]),
            random_state=self.config['random_state']
        )
        lstm_model.train(
            X_train, y_train,
            X_val=X_test,
            y_val=y_test,
            epochs=self.config['lstm_epochs'],
            timesteps=self.config['lstm_timesteps']
        )
        lstm_model.save_model(f"{self.config['models_dir']}/lstm_model.h5")

        models['LSTM'] = lstm_model
        self.execution_time['lstm_training'] = (datetime.now() - start_time).total_seconds()

        self.models = models
        return models

    def step_5_evaluate_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        ETAPA 5: Avaliação dos Modelos

        Args:
            X_test, y_test: Dados de teste

        Returns:
            Dicionário com resultados da avaliação
        """
        self.print_header("ETAPA 5: AVALIAÇÃO DOS MODELOS")

        results = {}

        # ==================== AVALIAR RANDOM FOREST ====================
        print("\n" + "=" * 70)
        print("📊 AVALIANDO RANDOM FOREST")
        print("=" * 70)

        rf_model = self.models['Random Forest']

        # Predições
        y_pred_rf = rf_model.predict(X_test)
        y_proba_rf = rf_model.predict_proba(X_test)

        # Avaliar
        evaluator_rf = ModelEvaluator(model_name='Random_Forest')
        report_rf = evaluator_rf.generate_full_report(
            y_test, y_pred_rf, y_proba_rf,
            output_dir=f"{self.config['output_dir']}/random_forest"
        )

        results['Random Forest'] = {
            'y_true': y_test,
            'y_pred': y_pred_rf,
            'y_proba': y_proba_rf,
            'metrics': report_rf['metrics']
        }

        # ==================== AVALIAR LSTM ====================
        print("\n" + "=" * 70)
        print("📊 AVALIANDO LSTM")
        print("=" * 70)

        lstm_model = self.models['LSTM']

        # Predições (considerando timesteps)
        y_pred_lstm = lstm_model.predict(X_test, timesteps=self.config['lstm_timesteps'])
        y_proba_lstm = lstm_model.predict_proba(X_test, timesteps=self.config['lstm_timesteps'])

        # Ajustar y_test para corresponder ao tamanho das predições
        y_test_lstm = y_test.values[self.config['lstm_timesteps']:]

        # Avaliar
        evaluator_lstm = ModelEvaluator(model_name='LSTM')
        report_lstm = evaluator_lstm.generate_full_report(
            y_test_lstm, y_pred_lstm, y_proba_lstm,
            output_dir=f"{self.config['output_dir']}/lstm"
        )

        results['LSTM'] = {
            'y_true': y_test_lstm,
            'y_pred': y_pred_lstm,
            'y_proba': y_proba_lstm,
            'metrics': report_lstm['metrics']
        }

        self.results = results
        return results

    def step_6_compare_and_save(self) -> None:
        """
        ETAPA 6: Comparação dos Modelos e Salvamento Final
        """
        self.print_header("ETAPA 6: COMPARAÇÃO E SALVAMENTO DE RESULTADOS")

        # Comparar modelos
        compare_models(self.results, output_dir=self.config['output_dir'])

        # Salvar resumo completo
        summary = {
            'config': self.config,
            'execution_time': self.execution_time,
            'results_summary': {
                model_name: {
                    'accuracy': results['metrics']['accuracy'],
                    'precision': results['metrics']['precision_weighted'],
                    'recall': results['metrics']['recall_weighted'],
                    'f1_score': results['metrics']['f1_weighted']
                }
                for model_name, results in self.results.items()
            },
            'timestamp': datetime.now().isoformat()
        }

        summary_path = f"{self.config['output_dir']}/pipeline_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Resumo do pipeline salvo em: {summary_path}")

        # Exibir tempo de execução
        print("\n⏱️  TEMPO DE EXECUÇÃO:")
        total_time = sum(self.execution_time.values())
        for step, time_seconds in self.execution_time.items():
            print(f"   {step}: {time_seconds:.2f}s ({time_seconds/total_time*100:.1f}%)")
        print(f"\n   TOTAL: {total_time:.2f}s ({total_time/60:.2f} minutos)")

    def run_full_pipeline(self) -> Dict:
        """
        Executa o pipeline completo.

        Returns:
            Dicionário com todos os resultados
        """
        self.print_header("🚀 INICIANDO PIPELINE COMPLETO DE ML", char="█")

        pipeline_start = datetime.now()

        try:
            # ETAPA 1: Especificação do Problema
            self.step_1_problem_specification()

            # ETAPA 2: Leitura e Limpeza
            df_clean = self.step_2_load_and_clean_data()

            # ETAPA 3: Pré-processamento
            X_train, X_test, y_train, y_test = self.step_3_preprocessing(df_clean)

            # ETAPA 4: Treinamento
            models = self.step_4_train_models(X_train, y_train, X_test, y_test)

            # ETAPA 5: Avaliação
            results = self.step_5_evaluate_models(X_test, y_test)

            # ETAPA 6: Comparação e Salvamento
            self.step_6_compare_and_save()

            # Tempo total
            total_pipeline_time = (datetime.now() - pipeline_start).total_seconds()

            self.print_header("✅ PIPELINE CONCLUÍDO COM SUCESSO!", char="█")
            print(f"\n⏱️  Tempo total de execução: {total_pipeline_time:.2f}s ({total_pipeline_time/60:.2f} minutos)")
            print(f"\n📂 Todos os resultados foram salvos em: {self.config['output_dir']}")

            return {
                'models': self.models,
                'results': self.results,
                'preprocessor': self.preprocessor,
                'execution_time': total_pipeline_time
            }

        except Exception as e:
            print(f"\n❌ ERRO NO PIPELINE: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """
    Função principal para executar o pipeline.
    """
    # Configurações do pipeline
    config = {
        'data_path': '/home/allan-cassio/Desktop/estudos/mi-service/py/data/bovespa_data.csv',
        'output_dir': '/home/allan-cassio/Desktop/estudos/mi-service/py/output',
        'models_dir': '/home/allan-cassio/Desktop/estudos/mi-service/py/models',
        'test_size': 0.3,
        'random_state': 42,
        'tune_hyperparameters': False,  # Mudar para True para otimização (mais lento)
        'lstm_epochs': 50,  # Reduzido para exemplo (use 100+ em produção)
        'lstm_timesteps': 10,
        'save_visualizations': True
    }

    # Criar e executar pipeline
    pipeline = BovespaPredictionPipeline(config=config)
    results = pipeline.run_full_pipeline()

    if results:
        print("\n" + "=" * 80)
        print("🎉 PIPELINE FINALIZADO!")
        print("=" * 80)
        print("\n📊 Próximos passos:")
        print("   1. Verifique os gráficos gerados em output/")
        print("   2. Analise o resumo em output/pipeline_summary.json")
        print("   3. Os modelos salvos estão em models/")
        print("   4. Use os modelos para fazer novas predições!")
    else:
        print("\n❌ O pipeline falhou. Verifique os erros acima.")


if __name__ == "__main__":
    main()
