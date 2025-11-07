"""
Módulo de Treinamento de Modelos para Predição do Índice Bovespa

Este módulo implementa dois modelos de Machine Learning:
1. Random Forest Classifier - Modelo baseado em ensemble de árvores
2. LSTM (Long Short-Term Memory) - Rede neural recorrente para séries temporais

Justificativas:
- Random Forest: Excelente para dados tabulares, robusto a outliers, fornece importância
  das features e não requer normalização estrita. Ideal para capturar relações não-lineares.

- LSTM: Especializado em séries temporais, captura dependências temporais de longo prazo,
  adequado para padrões sequenciais no mercado financeiro.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import pickle
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class RandomForestModel:
    """
    Modelo Random Forest para classificação da direção do Índice Bovespa.

    Justificativa da escolha:
    - Lida bem com dados tabulares e features heterogêneas
    - Robusto a outliers e não requer normalização estrita
    - Fornece importância das features (interpretabilidade)
    - Bom desempenho em problemas de classificação multiclasse
    - Menos propenso a overfitting devido ao ensemble de árvores
    """

    def __init__(self, random_state: int = 42):
        """
        Inicializa o modelo Random Forest.

        Args:
            random_state: Semente para reprodutibilidade
        """
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.feature_importance = None

    def get_default_params(self) -> Dict[str, Any]:
        """
        Retorna os hiperparâmetros padrão otimizados.

        Justificativa dos hiperparâmetros:
        - n_estimators=200: Número de árvores (mais árvores = mais robusto, mas mais lento)
        - max_depth=15: Profundidade máxima (evita overfitting)
        - min_samples_split=10: Mínimo de amostras para split (aumenta generalização)
        - min_samples_leaf=4: Mínimo de amostras por folha (suaviza decisões)
        - max_features='sqrt': Número de features por split (reduz correlação entre árvores)
        - class_weight='balanced': Compensa desbalanceamento de classes
        """
        return {
            'n_estimators': 200,
            'max_depth': 15,
            'min_samples_split': 10,
            'min_samples_leaf': 4,
            'max_features': 'sqrt',
            'class_weight': 'balanced',
            'random_state': self.random_state,
            'n_jobs': -1  # Usa todos os cores disponíveis
        }

    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              tune_hyperparameters: bool = False) -> None:
        """
        Treina o modelo Random Forest.

        Args:
            X_train: Features de treino
            y_train: Target de treino
            tune_hyperparameters: Se True, realiza busca de hiperparâmetros
        """
        print("\n" + "=" * 60)
        print("🌲 TREINANDO MODELO RANDOM FOREST")
        print("=" * 60)

        if tune_hyperparameters:
            print("\n🔍 Realizando Grid Search para otimização de hiperparâmetros...")
            self._tune_hyperparameters(X_train, y_train)
        else:
            print("\n⚙️  Usando hiperparâmetros padrão otimizados")
            params = self.get_default_params()
            self.model = RandomForestClassifier(**params)

        print(f"\n📊 Treinando com {X_train.shape[0]} amostras e {X_train.shape[1]} features...")
        self.model.fit(X_train, y_train)

        # Calcular importância das features
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print("\n✅ Treinamento concluído!")
        print("\n📈 Top 10 features mais importantes:")
        print(self.feature_importance.head(10).to_string(index=False))

    def _tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Realiza Grid Search para encontrar melhores hiperparâmetros.

        Args:
            X_train: Features de treino
            y_train: Target de treino
        """
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20],
            'min_samples_split': [5, 10, 15],
            'min_samples_leaf': [2, 4, 6],
            'max_features': ['sqrt', 'log2']
        }

        rf_base = RandomForestClassifier(
            random_state=self.random_state,
            class_weight='balanced',
            n_jobs=-1
        )

        grid_search = GridSearchCV(
            rf_base,
            param_grid,
            cv=5,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        self.best_params = grid_search.best_params_
        self.model = grid_search.best_estimator_

        print(f"\n✅ Melhores hiperparâmetros encontrados:")
        for param, value in self.best_params.items():
            print(f"   {param}: {value}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Realiza predições.

        Args:
            X: Features para predição

        Returns:
            Array com as predições
        """
        if self.model is None:
            raise ValueError("Modelo não treinado. Execute train() primeiro.")

        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Retorna probabilidades das classes.

        Args:
            X: Features para predição

        Returns:
            Array com probabilidades
        """
        if self.model is None:
            raise ValueError("Modelo não treinado. Execute train() primeiro.")

        return self.model.predict_proba(X)

    def save_model(self, filepath: str) -> None:
        """
        Salva o modelo treinado.

        Args:
            filepath: Caminho para salvar o modelo
        """
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'feature_importance': self.feature_importance,
                'best_params': self.best_params
            }, f)
        print(f"\n💾 Modelo Random Forest salvo em: {filepath}")

    @classmethod
    def load_model(cls, filepath: str):
        """
        Carrega um modelo salvo.

        Args:
            filepath: Caminho do modelo salvo

        Returns:
            Instância do modelo carregado
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        instance = cls()
        instance.model = data['model']
        instance.feature_importance = data['feature_importance']
        instance.best_params = data.get('best_params')

        print(f"\n📂 Modelo Random Forest carregado de: {filepath}")
        return instance


class LSTMModel:
    """
    Modelo LSTM para predição de séries temporais do Índice Bovespa.

    Justificativa da escolha:
    - Especializado em capturar dependências temporais de longo prazo
    - Adequado para padrões sequenciais em dados financeiros
    - Memória de longo e curto prazo permite aprender tendências complexas
    - Camadas densas intermediárias adicionam capacidade de abstração
    """

    def __init__(self, input_shape: Tuple[int, int], n_classes: int = 3,
                 random_state: int = 42):
        """
        Inicializa o modelo LSTM.

        Args:
            input_shape: (timesteps, features)
            n_classes: Número de classes (3: alta, estável, queda)
            random_state: Semente para reprodutibilidade
        """
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.random_state = random_state
        self.model = None
        self.history = None

        # Configurar seeds para reprodutibilidade
        np.random.seed(random_state)
        tf.random.set_seed(random_state)

    def build_model(self, learning_rate: float = 0.001) -> None:
        """
        Constrói a arquitetura do modelo LSTM.

        Arquitetura:
        1. LSTM(128) - Primeira camada recorrente
        2. Dropout(0.3) - Regularização
        3. LSTM(64) - Segunda camada recorrente
        4. Dropout(0.3)
        5. Dense(64, relu) - Camada densa intermediária
        6. BatchNormalization - Normalização
        7. Dropout(0.3)
        8. Dense(32, relu)
        9. Dense(n_classes, softmax) - Camada de saída

        Justificativa dos hiperparâmetros:
        - 128 e 64 unidades LSTM: Capacidade suficiente sem overfitting
        - Dropout 0.3: Previne overfitting
        - BatchNormalization: Estabiliza treinamento
        - learning_rate=0.001: Taxa de aprendizado conservadora
        """
        print("\n🏗️  Construindo arquitetura LSTM...")

        self.model = Sequential([
            # Primeira camada LSTM
            LSTM(128, return_sequences=True, input_shape=self.input_shape,
                 name='lstm_1'),
            Dropout(0.3, name='dropout_1'),

            # Segunda camada LSTM
            LSTM(64, return_sequences=False, name='lstm_2'),
            Dropout(0.3, name='dropout_2'),

            # Camadas densas intermediárias
            Dense(64, activation='relu', name='dense_1'),
            BatchNormalization(name='batch_norm_1'),
            Dropout(0.3, name='dropout_3'),

            Dense(32, activation='relu', name='dense_2'),
            Dropout(0.2, name='dropout_4'),

            # Camada de saída
            Dense(self.n_classes, activation='softmax', name='output')
        ])

        # Compilar modelo
        optimizer = Adam(learning_rate=learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        print("\n📋 Resumo da arquitetura:")
        self.model.summary()

    def prepare_sequences(self, X: pd.DataFrame, y: pd.Series = None,
                         timesteps: int = 10) -> Tuple:
        """
        Prepara sequências temporais para o LSTM.

        Args:
            X: Features
            y: Target (opcional)
            timesteps: Número de timesteps por sequência

        Returns:
            X_seq, y_seq (se y for fornecido) ou apenas X_seq
        """
        print(f"\n🔄 Preparando sequências temporais (timesteps={timesteps})...")

        X_array = X.values
        n_samples = len(X_array) - timesteps

        X_seq = np.array([X_array[i:i+timesteps] for i in range(n_samples)])

        if y is not None:
            y_array = y.values
            # Target é o valor após a sequência
            y_seq = y_array[timesteps:]

            # Converter de {-1, 0, 1} para {0, 1, 2}
            y_seq = y_seq + 1

            print(f"   ✅ Criadas {X_seq.shape[0]} sequências")
            print(f"   Shape X: {X_seq.shape}")
            print(f"   Shape y: {y_seq.shape}")

            return X_seq, y_seq
        else:
            print(f"   ✅ Criadas {X_seq.shape[0]} sequências")
            print(f"   Shape X: {X_seq.shape}")
            return X_seq

    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: pd.DataFrame = None, y_val: pd.Series = None,
              epochs: int = 100, batch_size: int = 32,
              timesteps: int = 10) -> None:
        """
        Treina o modelo LSTM.

        Args:
            X_train: Features de treino
            y_train: Target de treino
            X_val: Features de validação (opcional)
            y_val: Target de validação (opcional)
            epochs: Número de épocas
            batch_size: Tamanho do batch
            timesteps: Número de timesteps
        """
        print("\n" + "=" * 60)
        print("🧠 TREINANDO MODELO LSTM")
        print("=" * 60)

        # Preparar sequências
        X_train_seq, y_train_seq = self.prepare_sequences(X_train, y_train, timesteps)

        # Construir modelo se ainda não foi construído
        if self.model is None:
            input_shape = (timesteps, X_train.shape[1])
            self.input_shape = input_shape
            self.build_model()

        # Preparar validação se fornecida
        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_seq, y_val_seq = self.prepare_sequences(X_val, y_val, timesteps)
            validation_data = (X_val_seq, y_val_seq)

        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7,
                verbose=1
            )
        ]

        print(f"\n📊 Iniciando treinamento...")
        print(f"   Épocas: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Timesteps: {timesteps}")

        # Treinar
        self.history = self.model.fit(
            X_train_seq, y_train_seq,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        print("\n✅ Treinamento concluído!")

    def predict(self, X: pd.DataFrame, timesteps: int = 10) -> np.ndarray:
        """
        Realiza predições.

        Args:
            X: Features para predição
            timesteps: Número de timesteps

        Returns:
            Array com as predições (convertido de {0,1,2} para {-1,0,1})
        """
        if self.model is None:
            raise ValueError("Modelo não treinado. Execute train() primeiro.")

        X_seq = self.prepare_sequences(X, timesteps=timesteps)
        predictions = self.model.predict(X_seq, verbose=0)

        # Converter de probabilidades para classes
        y_pred = np.argmax(predictions, axis=1)

        # Converter de {0, 1, 2} para {-1, 0, 1}
        y_pred = y_pred - 1

        return y_pred

    def predict_proba(self, X: pd.DataFrame, timesteps: int = 10) -> np.ndarray:
        """
        Retorna probabilidades das classes.

        Args:
            X: Features para predição
            timesteps: Número de timesteps

        Returns:
            Array com probabilidades
        """
        if self.model is None:
            raise ValueError("Modelo não treinado. Execute train() primeiro.")

        X_seq = self.prepare_sequences(X, timesteps=timesteps)
        return self.model.predict(X_seq, verbose=0)

    def save_model(self, filepath: str) -> None:
        """
        Salva o modelo treinado.

        Args:
            filepath: Caminho para salvar o modelo
        """
        self.model.save(filepath)
        print(f"\n💾 Modelo LSTM salvo em: {filepath}")

    @classmethod
    def load_model(cls, filepath: str):
        """
        Carrega um modelo salvo.

        Args:
            filepath: Caminho do modelo salvo

        Returns:
            Instância do modelo carregado
        """
        instance = cls(input_shape=(10, 10))  # Placeholder
        instance.model = keras.models.load_model(filepath)
        print(f"\n📂 Modelo LSTM carregado de: {filepath}")
        return instance


def train_models(X_train: pd.DataFrame, y_train: pd.Series,
                X_val: pd.DataFrame, y_val: pd.Series,
                models_dir: str = '/home/allan-cassio/Desktop/estudos/mi-service/py/models') -> Dict:
    """
    Treina ambos os modelos (Random Forest e LSTM).

    Args:
        X_train: Features de treino
        y_train: Target de treino
        X_val: Features de validação
        y_val: Target de validação
        models_dir: Diretório para salvar os modelos

    Returns:
        Dicionário com os modelos treinados
    """
    print("\n" + "=" * 70)
    print("🚀 INICIANDO TREINAMENTO DE MÚLTIPLOS MODELOS")
    print("=" * 70)

    results = {}

    # 1. Treinar Random Forest
    print("\n📌 MODELO 1: Random Forest")
    rf_model = RandomForestModel()
    rf_model.train(X_train, y_train, tune_hyperparameters=False)
    rf_model.save_model(f'{models_dir}/random_forest_model.pkl')
    results['random_forest'] = rf_model

    # 2. Treinar LSTM
    print("\n📌 MODELO 2: LSTM")
    lstm_model = LSTMModel(input_shape=(10, X_train.shape[1]))
    lstm_model.train(X_train, y_train, X_val, y_val, epochs=100, timesteps=10)
    lstm_model.save_model(f'{models_dir}/lstm_model.h5')
    results['lstm'] = lstm_model

    print("\n" + "=" * 70)
    print("✅ TODOS OS MODELOS FORAM TREINADOS COM SUCESSO!")
    print("=" * 70)

    return results


if __name__ == "__main__":
    # Exemplo de uso
    import sys
    sys.path.append('/home/allan-cassio/Desktop/estudos/mi-service/py/src')

    try:
        # Carregar dados pré-processados
        with open('/home/allan-cassio/Desktop/estudos/mi-service/py/data/preprocessed_data.pkl', 'rb') as f:
            data = pickle.load(f)

        X_train = data['X_train']
        X_test = data['X_test']
        y_train = data['y_train']
        y_test = data['y_test']

        # Treinar modelos
        models = train_models(X_train, y_train, X_test, y_test)

        print("\n📊 Modelos treinados:")
        for name in models.keys():
            print(f"   ✅ {name}")

    except Exception as e:
        print(f"\n❌ Erro: {e}")
        print("\n   Execute primeiro o preprocessing.py para gerar os dados processados.")
