"""
Módulo de Pré-processamento de Dados para Predição do Índice Bovespa

Este módulo contém funções para:
- Limpeza de dados (valores ausentes, duplicatas, outliers)
- Criação de features derivadas (médias móveis, volatilidade, etc.)
- Codificação e normalização
- Divisão dos dados em treino e teste
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Classe responsável pelo pré-processamento dos dados do Índice Bovespa.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Carrega os dados do arquivo CSV.

        Args:
            filepath: Caminho para o arquivo de dados

        Returns:
            DataFrame com os dados carregados
        """
        print(f"📂 Carregando dados de {filepath}...")
        df = pd.read_csv(filepath)
        print(f"✅ Dados carregados: {df.shape[0]} linhas, {df.shape[1]} colunas")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Realiza a limpeza dos dados:
        - Remove duplicatas
        - Trata valores ausentes
        - Corrige inconsistências

        Args:
            df: DataFrame original

        Returns:
            DataFrame limpo
        """
        print("\n🧹 Iniciando limpeza dos dados...")

        # Cópia para não alterar o original
        df_clean = df.copy()

        # 1. Verificar e remover duplicatas
        duplicates = df_clean.duplicated().sum()
        if duplicates > 0:
            print(f"   ⚠️  Removendo {duplicates} linhas duplicadas")
            df_clean = df_clean.drop_duplicates()

        # 2. Tratar valores ausentes
        missing_before = df_clean.isnull().sum().sum()
        if missing_before > 0:
            print(f"   ⚠️  Valores ausentes encontrados: {missing_before}")

            # Para colunas numéricas: preencher com a mediana
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    median_val = df_clean[col].median()
                    df_clean[col].fillna(median_val, inplace=True)
                    print(f"      - {col}: preenchido com mediana ({median_val:.2f})")

            # Para colunas categóricas: preencher com a moda
            categorical_cols = df_clean.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if df_clean[col].isnull().any():
                    mode_val = df_clean[col].mode()[0]
                    df_clean[col].fillna(mode_val, inplace=True)
                    print(f"      - {col}: preenchido com moda ({mode_val})")

        # 3. Converter coluna de data se existir
        if 'date' in df_clean.columns or 'Date' in df_clean.columns:
            date_col = 'date' if 'date' in df_clean.columns else 'Date'
            df_clean[date_col] = pd.to_datetime(df_clean[date_col])
            df_clean = df_clean.sort_values(date_col).reset_index(drop=True)
            print(f"   ✅ Coluna de data convertida e ordenada")

        # 4. Remover outliers usando IQR (Interquartile Range)
        # Apenas para as colunas principais de preço
        price_columns = [col for col in df_clean.columns if any(x in col.lower()
                         for x in ['close', 'open', 'high', 'low', 'volume'])]

        outliers_removed = 0
        for col in price_columns:
            if col in df_clean.columns and df_clean[col].dtype in [np.float64, np.int64]:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 3 * IQR  # Usando 3*IQR para ser menos agressivo
                upper_bound = Q3 + 3 * IQR

                outliers = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()
                if outliers > 0:
                    df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
                    outliers_removed += outliers

        if outliers_removed > 0:
            print(f"   ⚠️  {outliers_removed} outliers removidos")

        print(f"✅ Limpeza concluída: {df_clean.shape[0]} linhas, {df_clean.shape[1]} colunas")
        return df_clean

    def create_features(self, df: pd.DataFrame, target_col: str = 'close') -> pd.DataFrame:
        """
        Cria features derivadas para melhorar a predição:
        - Médias móveis (7, 14, 21 dias)
        - Volatilidade
        - Variação percentual
        - RSI (Relative Strength Index)
        - MACD (Moving Average Convergence Divergence)

        Args:
            df: DataFrame limpo
            target_col: Nome da coluna alvo (preço de fechamento)

        Returns:
            DataFrame com features adicionadas
        """
        print("\n🔧 Criando features derivadas...")

        df_features = df.copy()

        # Garantir que existe a coluna target
        if target_col not in df_features.columns:
            print(f"   ⚠️  Coluna '{target_col}' não encontrada. Usando primeira coluna numérica.")
            numeric_cols = df_features.select_dtypes(include=[np.number]).columns
            target_col = numeric_cols[0] if len(numeric_cols) > 0 else df_features.columns[0]

        # 1. Médias Móveis
        for window in [7, 14, 21, 50]:
            df_features[f'MA_{window}'] = df_features[target_col].rolling(window=window).mean()
            print(f"   ✅ Média móvel de {window} dias criada")

        # 2. Volatilidade (desvio padrão móvel)
        df_features['volatility_7'] = df_features[target_col].rolling(window=7).std()
        df_features['volatility_21'] = df_features[target_col].rolling(window=21).std()
        print(f"   ✅ Volatilidade (7 e 21 dias) criada")

        # 3. Variação Percentual
        df_features['daily_return'] = df_features[target_col].pct_change()
        df_features['return_7d'] = df_features[target_col].pct_change(periods=7)
        df_features['return_21d'] = df_features[target_col].pct_change(periods=21)
        print(f"   ✅ Retornos percentuais criados")

        # 4. RSI (Relative Strength Index)
        delta = df_features[target_col].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df_features['RSI_14'] = 100 - (100 / (1 + rs))
        print(f"   ✅ RSI (14 dias) criado")

        # 5. MACD
        exp1 = df_features[target_col].ewm(span=12, adjust=False).mean()
        exp2 = df_features[target_col].ewm(span=26, adjust=False).mean()
        df_features['MACD'] = exp1 - exp2
        df_features['MACD_signal'] = df_features['MACD'].ewm(span=9, adjust=False).mean()
        print(f"   ✅ MACD criado")

        # 6. Bollinger Bands
        df_features['BB_middle'] = df_features[target_col].rolling(window=20).mean()
        bb_std = df_features[target_col].rolling(window=20).std()
        df_features['BB_upper'] = df_features['BB_middle'] + (bb_std * 2)
        df_features['BB_lower'] = df_features['BB_middle'] - (bb_std * 2)
        print(f"   ✅ Bollinger Bands criadas")

        # 7. Momentum
        df_features['momentum_5'] = df_features[target_col] - df_features[target_col].shift(5)
        df_features['momentum_10'] = df_features[target_col] - df_features[target_col].shift(10)
        print(f"   ✅ Momentum criado")

        # 8. Criar target (direção): 1=Alta, 0=Estável, -1=Queda
        # Baseado na variação do próximo dia
        df_features['price_change'] = df_features[target_col].shift(-1) - df_features[target_col]
        df_features['target'] = 0  # Estável

        # Definir thresholds (ajuste conforme necessário)
        threshold = df_features['price_change'].std() * 0.5
        df_features.loc[df_features['price_change'] > threshold, 'target'] = 1  # Alta
        df_features.loc[df_features['price_change'] < -threshold, 'target'] = -1  # Queda

        # Remover linhas com NaN geradas pelas operações de rolling/shift
        df_features = df_features.dropna()

        print(f"✅ Features criadas: {df_features.shape[1]} colunas totais")
        print(f"   Distribuição do target:")
        print(f"      Alta (1): {(df_features['target'] == 1).sum()}")
        print(f"      Estável (0): {(df_features['target'] == 0).sum()}")
        print(f"      Queda (-1): {(df_features['target'] == -1).sum()}")

        return df_features

    def select_features(self, df: pd.DataFrame, method: str = 'correlation') -> pd.DataFrame:
        """
        Seleciona as features mais relevantes.

        Args:
            df: DataFrame com todas as features
            method: Método de seleção ('correlation', 'all')

        Returns:
            DataFrame com features selecionadas
        """
        print(f"\n🎯 Selecionando features (método: {method})...")

        # Remover colunas não numéricas e target
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Remover colunas auxiliares
        exclude_cols = ['target', 'price_change']
        feature_cols = [col for col in feature_cols if col not in exclude_cols]

        if method == 'correlation':
            # Calcular correlação com o target
            correlations = df[feature_cols].corrwith(df['target']).abs()
            # Selecionar features com correlação > 0.1
            selected_features = correlations[correlations > 0.1].index.tolist()
            print(f"   ✅ {len(selected_features)} features selecionadas por correlação")
        else:
            selected_features = feature_cols
            print(f"   ✅ Usando todas as {len(selected_features)} features")

        self.feature_names = selected_features
        return df[selected_features + ['target']]

    def normalize_data(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Normaliza os dados usando StandardScaler.

        Args:
            df: DataFrame para normalizar
            fit: Se True, ajusta o scaler. Se False, apenas transforma.

        Returns:
            DataFrame normalizado
        """
        print("\n📊 Normalizando dados...")

        df_normalized = df.copy()
        feature_cols = [col for col in df_normalized.columns if col != 'target']

        if fit:
            df_normalized[feature_cols] = self.scaler.fit_transform(df_normalized[feature_cols])
            print("   ✅ Scaler ajustado e dados normalizados")
        else:
            df_normalized[feature_cols] = self.scaler.transform(df_normalized[feature_cols])
            print("   ✅ Dados normalizados usando scaler existente")

        return df_normalized

    def split_data(self, df: pd.DataFrame, test_size: float = 0.3,
                   time_series: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Divide os dados em treino e teste.

        Args:
            df: DataFrame completo
            test_size: Proporção para teste (padrão: 30%)
            time_series: Se True, usa divisão temporal. Se False, aleatória.

        Returns:
            X_train, X_test, y_train, y_test
        """
        print(f"\n✂️  Dividindo dados (test_size={test_size}, time_series={time_series})...")

        X = df.drop('target', axis=1)
        y = df['target']

        if time_series:
            # Divisão temporal: últimos test_size% para teste
            split_idx = int(len(df) * (1 - test_size))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            print(f"   ✅ Divisão temporal realizada")
        else:
            # Divisão aleatória
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            print(f"   ✅ Divisão aleatória realizada")

        print(f"   Treino: {X_train.shape[0]} amostras")
        print(f"   Teste: {X_test.shape[0]} amostras")

        return X_train, X_test, y_train, y_test

    def get_preprocessing_info(self) -> Dict[str, Any]:
        """
        Retorna informações sobre o pré-processamento realizado.

        Returns:
            Dicionário com informações
        """
        return {
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names
        }


def preprocess_pipeline(filepath: str, save_preprocessed: bool = True) -> Tuple:
    """
    Pipeline completo de pré-processamento.

    Args:
        filepath: Caminho para o arquivo de dados
        save_preprocessed: Se True, salva os dados processados

    Returns:
        X_train, X_test, y_train, y_test, preprocessor
    """
    print("=" * 60)
    print("🚀 INICIANDO PIPELINE DE PRÉ-PROCESSAMENTO")
    print("=" * 60)

    # Inicializar preprocessador
    preprocessor = DataPreprocessor()

    # 1. Carregar dados
    df = preprocessor.load_data(filepath)

    # 2. Limpar dados
    df_clean = preprocessor.clean_data(df)

    # 3. Criar features
    df_features = preprocessor.create_features(df_clean)

    # 4. Selecionar features
    df_selected = preprocessor.select_features(df_features, method='correlation')

    # 5. Normalizar dados
    df_normalized = preprocessor.normalize_data(df_selected, fit=True)

    # 6. Dividir em treino e teste
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_normalized, test_size=0.3)

    # 7. Salvar dados processados (opcional)
    if save_preprocessed:
        import pickle
        output_dir = '/home/allan-cassio/Desktop/estudos/mi-service/py/data'

        with open(f'{output_dir}/preprocessed_data.pkl', 'wb') as f:
            pickle.dump({
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test,
                'preprocessor': preprocessor
            }, f)
        print(f"\n💾 Dados processados salvos em {output_dir}/preprocessed_data.pkl")

    print("\n" + "=" * 60)
    print("✅ PRÉ-PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    # Exemplo de uso
    filepath = '/home/allan-cassio/Desktop/estudos/mi-service/py/data/bovespa_data.csv'

    try:
        X_train, X_test, y_train, y_test, preprocessor = preprocess_pipeline(filepath)

        print("\n📋 Resumo dos dados processados:")
        print(f"   Features: {X_train.shape[1]}")
        print(f"   Amostras de treino: {X_train.shape[0]}")
        print(f"   Amostras de teste: {X_test.shape[0]}")

    except Exception as e:
        print(f"\n❌ Erro: {e}")
        print("   Certifique-se de que o arquivo de dados existe em:")
        print(f"   {filepath}")
