"""
Módulo de Avaliação de Modelos para Predição do Índice Bovespa

Este módulo contém funções para avaliar o desempenho dos modelos treinados usando:
- Acurácia
- Precisão (Precision)
- Recall
- F1-Score (métrica principal)
- Matriz de Confusão
- Relatório de Classificação

Métrica Principal: F1-Score
Justificativa: O F1-Score é a métrica principal escolhida porque:
1. Equilibra Precisão e Recall (harmônica entre ambos)
2. É adequada para problemas com classes potencialmente desbalanceadas
3. Reflete melhor o desempenho geral em classificação multiclasse
4. Penaliza modelos que favorecem apenas uma métrica (precisão ou recall)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)
from typing import Dict, Tuple, Any
import pickle
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Classe para avaliar modelos de classificação.
    """

    def __init__(self, model_name: str = "Modelo"):
        """
        Inicializa o avaliador.

        Args:
            model_name: Nome do modelo sendo avaliado
        """
        self.model_name = model_name
        self.metrics = {}
        self.class_names = ['Queda', 'Estável', 'Alta']  # Mapeamento: -1, 0, 1

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                y_proba: np.ndarray = None) -> Dict[str, float]:
        """
        Calcula todas as métricas de avaliação.

        Args:
            y_true: Valores reais
            y_pred: Valores preditos
            y_proba: Probabilidades (opcional, para algumas métricas)

        Returns:
            Dicionário com todas as métricas
        """
        print("\n" + "=" * 60)
        print(f"📊 AVALIANDO MODELO: {self.model_name}")
        print("=" * 60)

        # 1. Acurácia
        accuracy = accuracy_score(y_true, y_pred)

        # 2. Precisão (weighted - média ponderada pelas classes)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)

        # 3. Recall (weighted)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)

        # 4. F1-Score (weighted) - MÉTRICA PRINCIPAL
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # 5. Métricas por classe
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

        # Armazenar métricas
        self.metrics = {
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class
        }

        # Exibir resultados
        print("\n📈 MÉTRICAS GERAIS (Weighted Average):")
        print(f"   ✅ Acurácia:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   ✅ Precisão:  {precision:.4f} ({precision*100:.2f}%)")
        print(f"   ✅ Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"   🎯 F1-Score:  {f1:.4f} ({f1*100:.2f}%) [MÉTRICA PRINCIPAL]")

        print("\n📊 MÉTRICAS POR CLASSE:")
        for i, class_name in enumerate(self.class_names):
            if i < len(precision_per_class):
                print(f"\n   Classe: {class_name}")
                print(f"      Precisão: {precision_per_class[i]:.4f}")
                print(f"      Recall:   {recall_per_class[i]:.4f}")
                print(f"      F1-Score: {f1_per_class[i]:.4f}")

        return self.metrics

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             save_path: str = None, figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Plota a matriz de confusão.

        Args:
            y_true: Valores reais
            y_pred: Valores preditos
            save_path: Caminho para salvar a figura (opcional)
            figsize: Tamanho da figura
        """
        print("\n📉 Gerando Matriz de Confusão...")

        # Calcular matriz de confusão
        cm = confusion_matrix(y_true, y_pred)

        # Criar figura
        plt.figure(figsize=figsize)

        # Plot heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Contagem'}
        )

        plt.title(f'Matriz de Confusão - {self.model_name}', fontsize=16, fontweight='bold')
        plt.ylabel('Valor Real', fontsize=12)
        plt.xlabel('Valor Predito', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Matriz de confusão salva em: {save_path}")

        plt.close()

    def plot_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   save_path: str = None, figsize: Tuple[int, int] = (12, 6)) -> None:
        """
        Plota o relatório de classificação como heatmap.

        Args:
            y_true: Valores reais
            y_pred: Valores preditos
            save_path: Caminho para salvar a figura (opcional)
            figsize: Tamanho da figura
        """
        print("\n📋 Gerando Relatório de Classificação...")

        # Gerar relatório
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )

        # Converter para DataFrame
        df_report = pd.DataFrame(report).transpose()
        df_report = df_report.iloc[:-3, :-1]  # Remover linhas de resumo e coluna 'support'

        # Criar figura
        plt.figure(figsize=figsize)

        # Plot heatmap
        sns.heatmap(
            df_report,
            annot=True,
            fmt='.3f',
            cmap='RdYlGn',
            cbar_kws={'label': 'Score'},
            vmin=0,
            vmax=1
        )

        plt.title(f'Relatório de Classificação - {self.model_name}', fontsize=16, fontweight='bold')
        plt.ylabel('Classes', fontsize=12)
        plt.xlabel('Métricas', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Relatório de classificação salvo em: {save_path}")

        plt.close()

        # Imprimir relatório textual também
        print("\n" + classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            zero_division=0
        ))

    def plot_metrics_comparison(self, save_path: str = None,
                               figsize: Tuple[int, int] = (14, 6)) -> None:
        """
        Plota comparação de métricas por classe.

        Args:
            save_path: Caminho para salvar a figura (opcional)
            figsize: Tamanho da figura
        """
        if not self.metrics:
            print("⚠️  Execute evaluate() primeiro!")
            return

        print("\n📊 Gerando Comparação de Métricas por Classe...")

        # Preparar dados
        metrics_df = pd.DataFrame({
            'Precisão': self.metrics['precision_per_class'],
            'Recall': self.metrics['recall_per_class'],
            'F1-Score': self.metrics['f1_per_class']
        }, index=self.class_names)

        # Criar figura com subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Plot 1: Barras agrupadas
        metrics_df.plot(kind='bar', ax=ax1, width=0.8, color=['#3498db', '#e74c3c', '#2ecc71'])
        ax1.set_title(f'Métricas por Classe - {self.model_name}', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Score', fontsize=12)
        ax1.set_xlabel('Classes', fontsize=12)
        ax1.set_ylim(0, 1.1)
        ax1.legend(loc='upper right')
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')

        # Plot 2: Métricas gerais
        general_metrics = pd.Series({
            'Acurácia': self.metrics['accuracy'],
            'Precisão': self.metrics['precision_weighted'],
            'Recall': self.metrics['recall_weighted'],
            'F1-Score': self.metrics['f1_weighted']
        })

        colors = ['#9b59b6', '#3498db', '#e74c3c', '#2ecc71']
        bars = ax2.bar(general_metrics.index, general_metrics.values, color=colors, alpha=0.7)
        ax2.set_title('Métricas Gerais (Weighted Average)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Score', fontsize=12)
        ax2.set_ylim(0, 1.1)
        ax2.grid(axis='y', alpha=0.3)

        # Adicionar valores nas barras
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontweight='bold')

        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   💾 Comparação de métricas salva em: {save_path}")

        plt.close()

    def generate_full_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                           y_proba: np.ndarray = None,
                           output_dir: str = None) -> Dict[str, Any]:
        """
        Gera relatório completo de avaliação com todas as visualizações.

        Args:
            y_true: Valores reais
            y_pred: Valores preditos
            y_proba: Probabilidades (opcional)
            output_dir: Diretório para salvar visualizações

        Returns:
            Dicionário com todas as métricas e informações
        """
        print("\n" + "=" * 70)
        print(f"📄 GERANDO RELATÓRIO COMPLETO - {self.model_name}")
        print("=" * 70)

        # 1. Calcular métricas
        metrics = self.evaluate(y_true, y_pred, y_proba)

        # 2. Gerar visualizações
        if output_dir:
            import os
            os.makedirs(output_dir, exist_ok=True)

            # Matriz de confusão
            self.plot_confusion_matrix(
                y_true, y_pred,
                save_path=f'{output_dir}/{self.model_name}_confusion_matrix.png'
            )

            # Relatório de classificação
            self.plot_classification_report(
                y_true, y_pred,
                save_path=f'{output_dir}/{self.model_name}_classification_report.png'
            )

            # Comparação de métricas
            self.plot_metrics_comparison(
                save_path=f'{output_dir}/{self.model_name}_metrics_comparison.png'
            )

            print("\n✅ Todas as visualizações foram salvas!")

        # 3. Análise adicional
        print("\n" + "=" * 70)
        print("📊 ANÁLISE ADICIONAL")
        print("=" * 70)

        # Distribuição das predições
        unique, counts = np.unique(y_pred, return_counts=True)
        print("\n📈 Distribuição das Predições:")
        for val, count in zip(unique, counts):
            class_idx = int(val + 1)  # Converter de {-1,0,1} para {0,1,2}
            if class_idx < len(self.class_names):
                percentage = (count / len(y_pred)) * 100
                print(f"   {self.class_names[class_idx]}: {count} ({percentage:.2f}%)")

        # Distribuição dos valores reais
        unique, counts = np.unique(y_true, return_counts=True)
        print("\n📊 Distribuição dos Valores Reais:")
        for val, count in zip(unique, counts):
            class_idx = int(val + 1)
            if class_idx < len(self.class_names):
                percentage = (count / len(y_true)) * 100
                print(f"   {self.class_names[class_idx]}: {count} ({percentage:.2f}%)")

        # Taxa de acerto por classe
        print("\n🎯 Taxa de Acerto por Classe:")
        cm = confusion_matrix(y_true, y_pred)
        for i, class_name in enumerate(self.class_names):
            if i < len(cm):
                total = cm[i].sum()
                correct = cm[i, i]
                accuracy_class = (correct / total * 100) if total > 0 else 0
                print(f"   {class_name}: {correct}/{total} ({accuracy_class:.2f}%)")

        print("\n" + "=" * 70)
        print("✅ RELATÓRIO COMPLETO GERADO COM SUCESSO!")
        print("=" * 70)

        # Retornar resumo
        return {
            'metrics': metrics,
            'confusion_matrix': cm,
            'model_name': self.model_name
        }


def compare_models(models_results: Dict[str, Dict], output_dir: str = None) -> None:
    """
    Compara o desempenho de múltiplos modelos.

    Args:
        models_results: Dicionário com resultados de cada modelo
                       {model_name: {'y_true': ..., 'y_pred': ..., 'metrics': ...}}
        output_dir: Diretório para salvar comparações
    """
    print("\n" + "=" * 70)
    print("🔍 COMPARAÇÃO ENTRE MODELOS")
    print("=" * 70)

    # Preparar dados para comparação
    comparison_data = []

    for model_name, results in models_results.items():
        metrics = results.get('metrics', {})
        comparison_data.append({
            'Modelo': model_name,
            'Acurácia': metrics.get('accuracy', 0),
            'Precisão': metrics.get('precision_weighted', 0),
            'Recall': metrics.get('recall_weighted', 0),
            'F1-Score': metrics.get('f1_weighted', 0)
        })

    df_comparison = pd.DataFrame(comparison_data)

    # Exibir tabela
    print("\n📊 Tabela Comparativa:")
    print(df_comparison.to_string(index=False))

    # Identificar melhor modelo
    best_model_idx = df_comparison['F1-Score'].idxmax()
    best_model = df_comparison.iloc[best_model_idx]

    print(f"\n🏆 MELHOR MODELO (baseado no F1-Score): {best_model['Modelo']}")
    print(f"   F1-Score: {best_model['F1-Score']:.4f}")
    print(f"   Acurácia: {best_model['Acurácia']:.4f}")

    # Gerar gráfico comparativo
    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(14, 8))

        x = np.arange(len(df_comparison))
        width = 0.2

        metrics_to_plot = ['Acurácia', 'Precisão', 'Recall', 'F1-Score']
        colors = ['#9b59b6', '#3498db', '#e74c3c', '#2ecc71']

        for i, metric in enumerate(metrics_to_plot):
            offset = width * (i - 1.5)
            bars = ax.bar(x + offset, df_comparison[metric], width,
                         label=metric, color=colors[i], alpha=0.8)

            # Adicionar valores nas barras
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Modelos', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Comparação de Desempenho entre Modelos', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_comparison['Modelo'])
        ax.legend(loc='upper right')
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = f'{output_dir}/models_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n💾 Comparação de modelos salva em: {save_path}")
        plt.close()


if __name__ == "__main__":
    # Exemplo de uso
    print("\n" + "=" * 70)
    print("📚 MÓDULO DE AVALIAÇÃO DE MODELOS")
    print("=" * 70)
    print("\nEste módulo fornece ferramentas para avaliar modelos de classificação.")
    print("\nPara usar:")
    print("   1. Execute preprocessing.py para preparar os dados")
    print("   2. Execute model_training.py para treinar os modelos")
    print("   3. Use este módulo para avaliar os modelos treinados")
    print("\n" + "=" * 70)
