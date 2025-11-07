# 📈 Predição do Índice Bovespa com Machine Learning

## 🎯 Objetivo do Projeto

Desenvolver e avaliar modelos de Machine Learning capazes de **predizer a direção do Índice Bovespa** (alta, queda ou estabilidade) utilizando dados históricos e indicadores técnicos do mercado financeiro.

---

## 📋 Especificação do Problema

### Tipo de Problema
- **Classificação Multiclasse** (3 classes)
- **Série Temporal Financeira**

### Classes Preditas
- **Alta (1)**: Quando o índice sobe acima de um threshold definido
- **Estável (0)**: Quando o índice permanece relativamente estável
- **Queda (-1)**: Quando o índice cai abaixo de um threshold definido

### Threshold
O threshold é calculado dinamicamente como **0.5 × desvio padrão** da variação diária de preços, permitindo adaptação à volatilidade do mercado.

---

## 🏗️ Arquitetura do Projeto

```
py/
├── data/
│   ├── bovespa_data.csv          # Dados brutos do Índice Bovespa
│   └── preprocessed_data.pkl      # Dados processados (gerado)
├── models/
│   ├── random_forest_model.pkl    # Modelo Random Forest treinado
│   └── lstm_model.h5              # Modelo LSTM treinado
├── output/
│   ├── random_forest/             # Visualizações do Random Forest
│   ├── lstm/                      # Visualizações do LSTM
│   ├── models_comparison.png      # Comparação entre modelos
│   └── pipeline_summary.json      # Resumo da execução
├── src/
│   ├── preprocessing.py           # Pré-processamento de dados
│   ├── model_training.py          # Treinamento dos modelos
│   ├── model_evaluation.py        # Avaliação e métricas
│   └── pipeline.py                # Pipeline completo
├── notebooks/                     # Jupyter notebooks (análise exploratória)
├── README.md                      # Este arquivo
└── requirements.txt               # Dependências do projeto
```

---

## 🔧 Pré-processamento e Tratamento de Dados

### 1. Limpeza dos Dados

#### Tratamento de Valores Ausentes
- **Colunas numéricas**: Preenchidas com a **mediana** (mais robusta a outliers)
- **Colunas categóricas**: Preenchidas com a **moda** (valor mais frequente)

```python
# Exemplo de implementação
for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
```

#### Remoção de Duplicatas
- Identificação e remoção automática de linhas duplicadas
- Log de quantas duplicatas foram removidas

#### Correção de Inconsistências
- **Datas**: Conversão para formato `datetime` e ordenação cronológica
- **Outliers**: Remoção usando método **IQR (Interquartile Range)**
  - Threshold: 3 × IQR (menos agressivo que o padrão de 1.5 × IQR)
  - Aplicado apenas em colunas de preço (close, open, high, low, volume)

```python
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 3 * IQR
upper_bound = Q3 + 3 * IQR
df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
```

### 2. Criação de Features Derivadas

#### Indicadores Técnicos Implementados

1. **Médias Móveis (Moving Averages)**
   - MA_7: Média móvel de 7 dias
   - MA_14: Média móvel de 14 dias
   - MA_21: Média móvel de 21 dias
   - MA_50: Média móvel de 50 dias

2. **Volatilidade**
   - volatility_7: Desvio padrão móvel de 7 dias
   - volatility_21: Desvio padrão móvel de 21 dias

3. **Retornos Percentuais**
   - daily_return: Variação percentual diária
   - return_7d: Retorno de 7 dias
   - return_21d: Retorno de 21 dias

4. **RSI (Relative Strength Index)**
   - RSI_14: Índice de força relativa de 14 dias
   - Fórmula: `RSI = 100 - (100 / (1 + RS))`
   - Onde: `RS = média de ganhos / média de perdas`

5. **MACD (Moving Average Convergence Divergence)**
   - MACD: Diferença entre EMA(12) e EMA(26)
   - MACD_signal: EMA(9) do MACD

6. **Bollinger Bands**
   - BB_upper: Banda superior (média + 2×desvio)
   - BB_middle: Média móvel de 20 dias
   - BB_lower: Banda inferior (média - 2×desvio)

7. **Momentum**
   - momentum_5: Diferença de preço em 5 dias
   - momentum_10: Diferença de preço em 10 dias

### 3. Seleção de Features

**Método Utilizado**: Correlação com o target

- Calcula-se a correlação de Pearson entre cada feature e o target
- Selecionam-se apenas features com **|correlação| > 0.1**
- Justificativa: Remove features irrelevantes, reduzindo dimensionalidade e overfitting

```python
correlations = df[feature_cols].corrwith(df['target']).abs()
selected_features = correlations[correlations > 0.1].index.tolist()
```

### 4. Normalização

**Método**: StandardScaler (Z-score normalization)

- Transforma os dados para média 0 e desvio padrão 1
- Fórmula: `z = (x - μ) / σ`
- **Justificativa**:
  - Necessário para LSTM (redes neurais são sensíveis à escala)
  - Melhora convergência do treinamento
  - Random Forest não requer, mas não prejudica

### 5. Divisão Treino/Teste

**Método**: Divisão Temporal (Time Series Split)

- **70% Treino / 30% Teste**
- Mantém ordem cronológica (não aleatória)
- **Justificativa**: Séries temporais não devem ser embaralhadas
  - Teste deve vir após treino temporalmente
  - Simula predição de dados futuros

```python
split_idx = int(len(df) * 0.7)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
```

---

## 🤖 Modelos de Machine Learning

### Modelo 1: Random Forest Classifier

#### Justificativa da Escolha
- ✅ **Excelente para dados tabulares**: Lida bem com features heterogêneas
- ✅ **Robusto a outliers**: Não requer normalização estrita
- ✅ **Interpretabilidade**: Fornece importância das features
- ✅ **Reduz overfitting**: Ensemble de múltiplas árvores decorrelacionadas
- ✅ **Não-linear**: Captura relações complexas sem especificação manual

#### Hiperparâmetros e Justificativas

| Hiperparâmetro | Valor | Justificativa |
|----------------|-------|---------------|
| `n_estimators` | 200 | Número de árvores - mais árvores = mais robusto, menos variância |
| `max_depth` | 15 | Profundidade máxima - evita overfitting, mantém generalização |
| `min_samples_split` | 10 | Mínimo de amostras para split - aumenta generalização |
| `min_samples_leaf` | 4 | Mínimo de amostras por folha - suaviza decisões |
| `max_features` | 'sqrt' | Features por split - reduz correlação entre árvores |
| `class_weight` | 'balanced' | Compensa desbalanceamento de classes automaticamente |
| `random_state` | 42 | Reprodutibilidade dos resultados |

#### Implementação

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1  # Usa todos os cores da CPU
)
```

### Modelo 2: LSTM (Long Short-Term Memory)

#### Justificativa da Escolha
- ✅ **Especializado em séries temporais**: Arquitetura projetada para dados sequenciais
- ✅ **Memória de longo prazo**: Captura dependências temporais distantes
- ✅ **Padrões complexos**: Aprende relações não-lineares e temporais automaticamente
- ✅ **Estado-da-arte em finanças**: Amplamente usado para predição de mercados

#### Arquitetura da Rede

```
Input Shape: (10 timesteps, n_features)
    ↓
LSTM(128 units, return_sequences=True)
    ↓
Dropout(0.3)
    ↓
LSTM(64 units, return_sequences=False)
    ↓
Dropout(0.3)
    ↓
Dense(64, activation='relu')
    ↓
BatchNormalization()
    ↓
Dropout(0.3)
    ↓
Dense(32, activation='relu')
    ↓
Dropout(0.2)
    ↓
Dense(3, activation='softmax')  # 3 classes
```

#### Hiperparâmetros e Justificativas

| Componente | Configuração | Justificativa |
|------------|--------------|---------------|
| **LSTM Layer 1** | 128 units | Capacidade suficiente para capturar padrões complexos |
| **LSTM Layer 2** | 64 units | Camada de abstração adicional |
| **Dropout** | 0.3 (30%) | Regularização - previne overfitting |
| **Batch Normalization** | - | Estabiliza e acelera treinamento |
| **Dense Layers** | 64 → 32 | Camadas de abstração intermediárias |
| **Optimizer** | Adam | Adaptativo, converge rápido |
| **Learning Rate** | 0.001 | Taxa conservadora, evita overshooting |
| **Loss** | Sparse Categorical Crossentropy | Adequada para classificação multiclasse |
| **Epochs** | 100 | Com Early Stopping (patience=15) |
| **Batch Size** | 32 | Balanço entre estabilidade e velocidade |
| **Timesteps** | 10 | Janela temporal de 10 dias |

#### Callbacks Implementados

1. **EarlyStopping**
   - Monitora: `val_loss`
   - Patience: 15 épocas
   - Restaura melhores pesos automaticamente

2. **ReduceLROnPlateau**
   - Reduz learning rate quando estagna
   - Factor: 0.5 (divide por 2)
   - Patience: 7 épocas

---

## 📊 Avaliação de Desempenho

### Métricas Implementadas

#### 1. Acurácia (Accuracy)
- **Fórmula**: `(VP + VN) / Total`
- **Uso**: Visão geral do desempenho
- **Limitação**: Pode enganar em datasets desbalanceados

#### 2. Precisão (Precision)
- **Fórmula**: `VP / (VP + FP)`
- **Interpretação**: Das predições positivas, quantas estão corretas?
- **Quando usar**: Quando falsos positivos são custosos

#### 3. Recall (Sensibilidade)
- **Fórmula**: `VP / (VP + FN)`
- **Interpretação**: Dos casos positivos reais, quantos foram detectados?
- **Quando usar**: Quando falsos negativos são custosos

#### 4. F1-Score ⭐ **MÉTRICA PRINCIPAL**
- **Fórmula**: `2 × (Precisão × Recall) / (Precisão + Recall)`
- **Tipo**: Média harmônica entre Precisão e Recall
- **Justificativa da Escolha**:
  - ✅ Equilibra precisão e recall (ambos são importantes)
  - ✅ Adequada para classes potencialmente desbalanceadas
  - ✅ Penaliza modelos que favorecem apenas uma métrica
  - ✅ Mais informativa que acurácia isolada
  - ✅ Padrão da indústria para classificação multiclasse

#### 5. Matriz de Confusão
- Visualização de acertos e erros por classe
- Identifica confusões específicas entre classes

### Exemplo de Interpretação

```
Matriz de Confusão:
                Predito
              Queda  Estável  Alta
Real Queda      45      3      2
     Estável     5     38      7
     Alta        2      4     44

Interpretação:
- Modelo acerta bem "Queda" e "Alta"
- Confunde um pouco "Estável" com "Alta"
```

---

## 🚀 Pipeline Completo

### Execução do Pipeline

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Executar pipeline completo
cd src
python pipeline.py
```

### Etapas do Pipeline

1. **Especificação do Problema**
   - Define objetivos e métricas
   - Documenta escolhas metodológicas

2. **Leitura e Limpeza**
   - Carrega dados brutos
   - Remove duplicatas e trata valores ausentes
   - Corrige inconsistências

3. **Pré-processamento**
   - Cria features derivadas (indicadores técnicos)
   - Seleciona features relevantes
   - Normaliza dados
   - Divide em treino/teste

4. **Treinamento**
   - Treina Random Forest
   - Treina LSTM
   - Salva modelos treinados

5. **Avaliação**
   - Calcula métricas para cada modelo
   - Gera visualizações (matriz de confusão, etc.)
   - Cria relatórios detalhados

6. **Comparação e Salvamento**
   - Compara desempenho dos modelos
   - Identifica melhor modelo
   - Salva todos os resultados

### Saídas Geradas

```
output/
├── random_forest/
│   ├── Random_Forest_confusion_matrix.png
│   ├── Random_Forest_classification_report.png
│   └── Random_Forest_metrics_comparison.png
├── lstm/
│   ├── LSTM_confusion_matrix.png
│   ├── LSTM_classification_report.png
│   └── LSTM_metrics_comparison.png
├── models_comparison.png
├── pipeline_summary.json
└── problem_specification.txt
```

---

## 📦 Dependências

### requirements.txt

```
# Core ML & Data Science
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0

# Deep Learning
tensorflow>=2.13.0
keras>=2.13.0

# Visualização
matplotlib>=3.7.0
seaborn>=0.12.0

# Utilities
pickle-mixin>=1.0.2
```

### Instalação

```bash
pip install -r requirements.txt
```

---

## 🎯 Como Usar

### 1. Preparar os Dados

Coloque seu arquivo CSV em `data/bovespa_data.csv` com as seguintes colunas:
- `date` ou `Date`: Data da observação
- `close`: Preço de fechamento
- `open`: Preço de abertura (opcional)
- `high`: Preço máximo (opcional)
- `low`: Preço mínimo (opcional)
- `volume`: Volume negociado (opcional)

### 2. Executar Módulos Individualmente

```python
# Pré-processamento apenas
from src.preprocessing import preprocess_pipeline
X_train, X_test, y_train, y_test, preprocessor = preprocess_pipeline(
    'data/bovespa_data.csv'
)

# Treinamento apenas
from src.model_training import train_models
models = train_models(X_train, y_train, X_test, y_test)

# Avaliação apenas
from src.model_evaluation import ModelEvaluator
evaluator = ModelEvaluator(model_name='Random_Forest')
evaluator.generate_full_report(y_test, y_pred, output_dir='output/rf')
```

### 3. Executar Pipeline Completo

```python
from src.pipeline import BovespaPredictionPipeline

# Configurar pipeline
config = {
    'data_path': 'data/bovespa_data.csv',
    'test_size': 0.3,
    'lstm_epochs': 100,
    'tune_hyperparameters': False
}

# Executar
pipeline = BovespaPredictionPipeline(config=config)
results = pipeline.run_full_pipeline()
```

### 4. Fazer Predições com Modelo Treinado

```python
# Carregar modelo Random Forest
from src.model_training import RandomForestModel
rf_model = RandomForestModel.load_model('models/random_forest_model.pkl')

# Fazer predições
predictions = rf_model.predict(X_new)

# Carregar modelo LSTM
from src.model_training import LSTMModel
lstm_model = LSTMModel.load_model('models/lstm_model.h5')

# Fazer predições (com timesteps)
predictions = lstm_model.predict(X_new, timesteps=10)
```

---

## 📈 Resultados Esperados

### Métricas Típicas

Com um dataset bem balanceado e indicadores técnicos adequados:

- **Random Forest**:
  - Acurácia: 60-75%
  - F1-Score: 0.58-0.72
  - Melhor em: Interpretabilidade e robustez

- **LSTM**:
  - Acurácia: 55-70%
  - F1-Score: 0.55-0.68
  - Melhor em: Capturar padrões temporais complexos

> **Nota**: Predição de mercados financeiros é inerentemente difícil.
> Acurácias acima de 60% já são consideradas boas para este problema.

---

## 🔄 Reprodutibilidade

### Seeds Configuradas

```python
random_state = 42

# NumPy
np.random.seed(42)

# TensorFlow
tf.random.set_seed(42)

# Scikit-learn
RandomForestClassifier(random_state=42)
```

### Versionamento

- Python: 3.8+
- TensorFlow: 2.13+
- Scikit-learn: 1.3+

---

## 🐛 Troubleshooting

### Erro: "Arquivo não encontrado"
```bash
# Certifique-se de que o arquivo existe
ls data/bovespa_data.csv

# Ou ajuste o caminho em pipeline.py
config['data_path'] = 'seu/caminho/aqui.csv'
```

### Erro: "Out of Memory" (LSTM)
```python
# Reduza batch_size ou epochs
config['lstm_epochs'] = 50
# No código LSTM, ajuste batch_size
history = model.fit(..., batch_size=16)
```

### Advertências do TensorFlow
```python
# Adicione no início do código
import warnings
warnings.filterwarnings('ignore')
```

---

## 📚 Referências

### Papers e Artigos
1. Breiman, L. (2001). "Random Forests". Machine Learning.
2. Hochreiter, S., & Schmidhuber, J. (1997). "Long Short-Term Memory". Neural Computation.
3. Fischer, T., & Krauss, C. (2018). "Deep learning with long short-term memory networks for financial market predictions".

### Documentação
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)

---

## 👥 Autor

Desenvolvido como projeto de Machine Learning para predição do Índice Bovespa.

---

## 📝 Licença

Este projeto é para fins educacionais.

---

## ⚠️ Disclaimer

**IMPORTANTE**: Este projeto é apenas para fins educacionais e de pesquisa.

- Não constitui aconselhamento financeiro
- Não deve ser usado para decisões reais de investimento
- Mercados financeiros são imprevisíveis e de alto risco
- Sempre consulte um profissional certificado antes de investir

---

## 🎓 Conceitos Aprendidos

### Machine Learning
- ✅ Classificação multiclasse
- ✅ Ensemble methods (Random Forest)
- ✅ Redes neurais recorrentes (LSTM)
- ✅ Feature engineering
- ✅ Avaliação de modelos
- ✅ Pipeline de ML

### Finanças
- ✅ Indicadores técnicos (RSI, MACD, Bollinger Bands)
- ✅ Análise de séries temporais
- ✅ Volatilidade e momentum
- ✅ Médias móveis

### Engenharia de Software
- ✅ Código modular e reutilizável
- ✅ Documentação completa
- ✅ Boas práticas (PEP 8)
- ✅ Reprodutibilidade
- ✅ Versionamento

---

## 📞 Contato

Para dúvidas ou sugestões sobre este projeto, abra uma issue no repositório.

---

**Última atualização**: 2025-01-07
