# 📓 Exemplo de Análise Exploratória em Jupyter Notebook

## Como usar este notebook

Este arquivo é um template em Markdown. Para criar um Jupyter Notebook real:

```bash
jupyter notebook
# Crie um novo notebook Python 3 e cole o código abaixo
```

---

## 📊 Análise Exploratória do Índice Bovespa

### 1. Imports e Setup

```python
import sys
sys.path.append('../src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import DataPreprocessor
from model_training import RandomForestModel, LSTMModel
from model_evaluation import ModelEvaluator

# Configurações de visualização
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
%matplotlib inline

# Configurações do pandas
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)

print("✅ Imports concluídos!")
```

---

### 2. Carregar e Explorar Dados

```python
# Carregar dados brutos
df = pd.read_csv('../data/bovespa_data.csv')

# Informações básicas
print("📊 Informações do Dataset:")
print(f"   Linhas: {len(df)}")
print(f"   Colunas: {len(df.columns)}")
print(f"   Período: {df['date'].min()} até {df['date'].max()}")

# Preview
display(df.head(10))

# Estatísticas descritivas
display(df.describe())

# Verificar valores ausentes
print("\n🔍 Valores Ausentes:")
print(df.isnull().sum())
```

---

### 3. Visualizações Exploratórias

```python
# Configurar figure
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# 1. Série temporal do preço de fechamento
df['date'] = pd.to_datetime(df['date'])
ax1 = axes[0, 0]
ax1.plot(df['date'], df['close'], linewidth=1)
ax1.set_title('Índice Bovespa - Preço de Fechamento', fontsize=14, fontweight='bold')
ax1.set_xlabel('Data')
ax1.set_ylabel('Preço')
ax1.grid(alpha=0.3)

# 2. Distribuição dos retornos diários
returns = df['close'].pct_change().dropna()
ax2 = axes[0, 1]
ax2.hist(returns, bins=50, edgecolor='black', alpha=0.7)
ax2.set_title('Distribuição dos Retornos Diários', fontsize=14, fontweight='bold')
ax2.set_xlabel('Retorno (%)')
ax2.set_ylabel('Frequência')
ax2.axvline(0, color='red', linestyle='--', linewidth=2)

# 3. Volume negociado
ax3 = axes[1, 0]
ax3.bar(df['date'], df['volume'], width=1, alpha=0.6)
ax3.set_title('Volume Negociado', fontsize=14, fontweight='bold')
ax3.set_xlabel('Data')
ax3.set_ylabel('Volume')
ax3.grid(alpha=0.3)

# 4. Volatilidade móvel (30 dias)
volatility = returns.rolling(window=30).std() * np.sqrt(252)  # Anualizada
ax4 = axes[1, 1]
ax4.plot(df['date'][30:], volatility[30:], color='orange', linewidth=1.5)
ax4.set_title('Volatilidade Móvel (30 dias, anualizada)', fontsize=14, fontweight='bold')
ax4.set_xlabel('Data')
ax4.set_ylabel('Volatilidade')
ax4.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# Estatísticas dos retornos
print("\n📈 Estatísticas dos Retornos Diários:")
print(f"   Média: {returns.mean():.4%}")
print(f"   Mediana: {returns.median():.4%}")
print(f"   Desvio Padrão: {returns.std():.4%}")
print(f"   Mínimo: {returns.min():.4%}")
print(f"   Máximo: {returns.max():.4%}")
print(f"   Assimetria: {returns.skew():.4f}")
print(f"   Curtose: {returns.kurtosis():.4f}")
```

---

### 4. Análise de Indicadores Técnicos

```python
# Calcular indicadores manualmente para visualização
df['MA_7'] = df['close'].rolling(window=7).mean()
df['MA_21'] = df['close'].rolling(window=21).mean()
df['MA_50'] = df['close'].rolling(window=50).mean()

# Plot
plt.figure(figsize=(16, 8))
plt.plot(df['date'], df['close'], label='Preço de Fechamento', linewidth=1.5, alpha=0.8)
plt.plot(df['date'], df['MA_7'], label='MA 7 dias', linewidth=1, linestyle='--')
plt.plot(df['date'], df['MA_21'], label='MA 21 dias', linewidth=1, linestyle='--')
plt.plot(df['date'], df['MA_50'], label='MA 50 dias', linewidth=1, linestyle='--')

plt.title('Índice Bovespa com Médias Móveis', fontsize=16, fontweight='bold')
plt.xlabel('Data', fontsize=12)
plt.ylabel('Preço', fontsize=12)
plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

### 5. Pré-processamento

```python
# Inicializar preprocessador
preprocessor = DataPreprocessor()

# Limpar dados
df_clean = preprocessor.clean_data(df)

# Criar features
df_features = preprocessor.create_features(df_clean)

# Selecionar features
df_selected = preprocessor.select_features(df_features)

# Visualizar importância das features (por correlação)
correlations = df_features.drop(['target', 'price_change'], axis=1).corrwith(df_features['target']).abs()
correlations = correlations.sort_values(ascending=False)

plt.figure(figsize=(12, 8))
correlations.head(20).plot(kind='barh', color='steelblue')
plt.title('Top 20 Features por Correlação com Target', fontsize=14, fontweight='bold')
plt.xlabel('|Correlação|')
plt.ylabel('Features')
plt.grid(alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

print(f"\n✅ Features selecionadas: {len(preprocessor.feature_names)}")
```

---

### 6. Distribuição das Classes

```python
# Contagem das classes
class_counts = df_features['target'].value_counts()

# Mapeamento
class_names = {-1: 'Queda', 0: 'Estável', 1: 'Alta'}
class_counts.index = class_counts.index.map(class_names)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico de barras
colors = ['red', 'gray', 'green']
class_counts.plot(kind='bar', ax=ax1, color=colors, edgecolor='black')
ax1.set_title('Distribuição das Classes', fontsize=14, fontweight='bold')
ax1.set_ylabel('Contagem')
ax1.set_xlabel('Classe')
ax1.grid(alpha=0.3, axis='y')

# Pie chart
ax2.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90, textprops={'fontsize': 12})
ax2.set_title('Proporção das Classes', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()

print("\n📊 Distribuição das Classes:")
for class_name, count in class_counts.items():
    percentage = (count / class_counts.sum()) * 100
    print(f"   {class_name}: {count} ({percentage:.2f}%)")
```

---

### 7. Treinar Modelos Rapidamente

```python
# Normalizar e dividir dados
df_normalized = preprocessor.normalize_data(df_selected, fit=True)
X_train, X_test, y_train, y_test = preprocessor.split_data(df_normalized, test_size=0.3)

print(f"✅ Dados divididos:")
print(f"   Treino: {len(X_train)} amostras")
print(f"   Teste: {len(X_test)} amostras")

# Treinar Random Forest
print("\n🌲 Treinando Random Forest...")
rf_model = RandomForestModel()
rf_model.train(X_train, y_train)

# Fazer predições
y_pred_rf = rf_model.predict(X_test)

# Avaliar
evaluator_rf = ModelEvaluator(model_name='Random_Forest')
metrics_rf = evaluator_rf.evaluate(y_test, y_pred_rf)
```

---

### 8. Visualizar Importância das Features (Random Forest)

```python
# Obter importância
feature_importance = rf_model.feature_importance.head(20)

# Plot
plt.figure(figsize=(12, 8))
plt.barh(range(len(feature_importance)), feature_importance['importance'], color='forestgreen')
plt.yticks(range(len(feature_importance)), feature_importance['feature'])
plt.xlabel('Importância', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.title('Top 20 Features Mais Importantes (Random Forest)', fontsize=14, fontweight='bold')
plt.grid(alpha=0.3, axis='x')
plt.tight_layout()
plt.show()
```

---

### 9. Análise de Erros

```python
# Matriz de confusão manual
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred_rf)

# Plot
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Queda', 'Estável', 'Alta'],
            yticklabels=['Queda', 'Estável', 'Alta'])
plt.title('Matriz de Confusão - Random Forest', fontsize=14, fontweight='bold')
plt.ylabel('Valor Real')
plt.xlabel('Valor Predito')
plt.tight_layout()
plt.show()

# Análise de erros por classe
print("\n🎯 Taxa de Acerto por Classe:")
for i, class_name in enumerate(['Queda', 'Estável', 'Alta']):
    if i < len(cm):
        total = cm[i].sum()
        correct = cm[i, i]
        accuracy = (correct / total * 100) if total > 0 else 0
        print(f"   {class_name}: {correct}/{total} ({accuracy:.2f}%)")
```

---

### 10. Salvar Resultados

```python
# Salvar modelo
rf_model.save_model('../models/rf_notebook.pkl')

# Salvar dados processados
import pickle
with open('../data/processed_notebook.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'preprocessor': preprocessor
    }, f)

print("💾 Modelo e dados salvos!")
```

---

## 🎯 Conclusões

Adicione suas conclusões aqui após a análise:

1. **Distribuição dos dados**: [suas observações]
2. **Features mais importantes**: [suas observações]
3. **Desempenho do modelo**: [suas observações]
4. **Próximos passos**: [suas ideias]

---

## 📚 Exercícios Adicionais

1. Experimente diferentes períodos de médias móveis
2. Adicione novos indicadores técnicos
3. Compare com outros modelos (SVM, XGBoost)
4. Analise a correlação entre features
5. Implemente backtesting de estratégias

---

**Dica**: Salve este notebook como `analysis.ipynb` e continue explorando!
