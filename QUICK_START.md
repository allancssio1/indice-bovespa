# 🚀 Guia de Início Rápido

## ⏱️ Execução em 5 Minutos

### 1. Instalar Dependências (2 min)

```bash
cd py
pip install -r requirements.txt
```

### 2. Baixar Dados do Índice Bovespa (1 min)

```bash
cd scripts
python download_bovespa_data.py
```

Ou com período customizado:
```bash
python download_bovespa_data.py --start 2019-01-01 --end 2024-12-31
```

### 3. Executar Pipeline Completo (2 min)

```bash
cd ../src
python pipeline.py
```

### 4. Verificar Resultados

Os resultados estarão em:
- **Modelos treinados**: `models/`
  - `random_forest_model.pkl`
  - `lstm_model.h5`

- **Visualizações e métricas**: `output/`
  - `random_forest/` - Gráficos do Random Forest
  - `lstm/` - Gráficos do LSTM
  - `models_comparison.png` - Comparação entre modelos
  - `pipeline_summary.json` - Resumo completo

---

## 📊 Execução Modular

### Apenas Pré-processamento

```python
from src.preprocessing import preprocess_pipeline

X_train, X_test, y_train, y_test, preprocessor = preprocess_pipeline(
    'data/bovespa_data.csv'
)
```

### Apenas Treinamento

```python
from src.model_training import RandomForestModel, LSTMModel

# Random Forest
rf = RandomForestModel()
rf.train(X_train, y_train)
rf.save_model('models/rf.pkl')

# LSTM
lstm = LSTMModel(input_shape=(10, X_train.shape[1]))
lstm.train(X_train, y_train, X_test, y_test, epochs=50)
lstm.save_model('models/lstm.h5')
```

### Apenas Avaliação

```python
from src.model_evaluation import ModelEvaluator

# Carregar modelo
from src.model_training import RandomForestModel
model = RandomForestModel.load_model('models/random_forest_model.pkl')

# Fazer predições
y_pred = model.predict(X_test)

# Avaliar
evaluator = ModelEvaluator(model_name='Random_Forest')
evaluator.generate_full_report(y_test, y_pred, output_dir='output/rf')
```

---

## 🧪 Exemplo Completo em Notebook

```python
# 1. Imports
from src.pipeline import BovespaPredictionPipeline

# 2. Configurar
config = {
    'data_path': 'data/bovespa_data.csv',
    'test_size': 0.3,
    'random_state': 42,
    'lstm_epochs': 50,
    'tune_hyperparameters': False  # True para otimização (mais lento)
}

# 3. Executar
pipeline = BovespaPredictionPipeline(config=config)
results = pipeline.run_full_pipeline()

# 4. Acessar resultados
print("Modelos treinados:", list(results['models'].keys()))
print("Métricas:", results['results']['Random Forest']['metrics'])
```

---

## 🎯 Fazer Predições em Novos Dados

```python
import pandas as pd
from src.model_training import RandomForestModel
from src.preprocessing import DataPreprocessor

# 1. Carregar modelo e preprocessador
model = RandomForestModel.load_model('models/random_forest_model.pkl')

import pickle
with open('output/preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)
    preprocessor = data['preprocessor']

# 2. Preparar novos dados
new_data = pd.read_csv('data/novos_dados.csv')

# Limpar
new_data_clean = preprocessor.clean_data(new_data)

# Criar features
new_data_features = preprocessor.create_features(new_data_clean)

# Selecionar e normalizar
new_data_selected = new_data_features[preprocessor.feature_names + ['target']]
new_data_normalized = preprocessor.normalize_data(new_data_selected, fit=False)

# 3. Predizer
X_new = new_data_normalized.drop('target', axis=1)
predictions = model.predict(X_new)

# 4. Interpretar
print("Predições:")
for i, pred in enumerate(predictions[:10]):
    if pred == 1:
        print(f"Dia {i+1}: ALTA 📈")
    elif pred == 0:
        print(f"Dia {i+1}: ESTÁVEL ➡️")
    else:
        print(f"Dia {i+1}: QUEDA 📉")
```

---

## 🔧 Personalização Rápida

### Ajustar Hiperparâmetros do Random Forest

Edite em `src/model_training.py`:
```python
def get_default_params(self) -> Dict[str, Any]:
    return {
        'n_estimators': 300,      # Mais árvores
        'max_depth': 20,          # Mais profundidade
        'min_samples_split': 5,   # Menos restritivo
        # ... outros params
    }
```

### Ajustar Arquitetura do LSTM

Edite em `src/model_training.py`:
```python
def build_model(self, learning_rate: float = 0.001) -> None:
    self.model = Sequential([
        LSTM(256, return_sequences=True, ...),  # Mais unidades
        Dropout(0.4),                           # Mais dropout
        LSTM(128, ...),
        # ... resto da arquitetura
    ])
```

### Adicionar Novas Features

Edite em `src/preprocessing.py`, método `create_features()`:
```python
# Adicione seus indicadores customizados
df_features['custom_indicator'] = sua_função(df_features[target_col])
```

---

## 📈 Benchmark de Performance

Tempos aproximados de execução (CPU Intel i7, 16GB RAM):

| Etapa | Tempo | Dataset (5 anos) |
|-------|-------|------------------|
| Download de dados | ~10s | 1,200 linhas |
| Pré-processamento | ~5s | 1,200 → 1,150 |
| Treino Random Forest | ~15s | 200 árvores |
| Treino LSTM | ~120s | 50 épocas |
| Avaliação | ~10s | Ambos modelos |
| **TOTAL** | **~2.5 min** | Pipeline completo |

Com `tune_hyperparameters=True`:
- Random Forest: +10-30 minutos (Grid Search)

Com `lstm_epochs=100`:
- LSTM: +2-3 minutos

---

## ❓ FAQ

### Q: O pipeline falha com "arquivo não encontrado"
**A:** Certifique-se de baixar os dados primeiro:
```bash
cd scripts
python download_bovespa_data.py
```

### Q: Como usar meus próprios dados?
**A:** Coloque seu CSV em `data/` com colunas:
- `date`: Data (formato: YYYY-MM-DD)
- `close`: Preço de fechamento (obrigatório)
- `open`, `high`, `low`, `volume`: Opcional

Ajuste o caminho em `pipeline.py`:
```python
config['data_path'] = 'data/meu_arquivo.csv'
```

### Q: LSTM está muito lento
**A:** Reduza épocas ou use GPU:
```python
config['lstm_epochs'] = 30  # Ao invés de 100
```

### Q: Como comparar mais modelos?
**A:** Adicione novos modelos em `model_training.py` e `pipeline.py`.

---

## 🐛 Troubleshooting Rápido

```bash
# Reinstalar dependências
pip install --upgrade -r requirements.txt

# Limpar cache
rm -rf __pycache__ src/__pycache__

# Remover dados antigos
rm -rf output/* models/*

# Verificar instalação
python -c "import tensorflow; print(tensorflow.__version__)"
python -c "import sklearn; print(sklearn.__version__)"
```

---

## 📚 Próximos Passos

1. ✅ Execute o pipeline básico
2. 📊 Analise os gráficos gerados
3. 🔧 Experimente ajustar hiperparâmetros
4. 📈 Teste com diferentes períodos de dados
5. 🚀 Adicione seus próprios indicadores técnicos
6. 🎯 Use os modelos para fazer predições reais

---

**Dica**: Para desenvolvimento, use Jupyter Notebooks em `notebooks/` para experimentação interativa!

```bash
jupyter notebook
```

Bons estudos! 🎓
