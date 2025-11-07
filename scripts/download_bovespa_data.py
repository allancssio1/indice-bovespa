"""
Script para Download de Dados do Índice Bovespa (^BVSP)

Este script utiliza a API do Yahoo Finance para baixar dados históricos
do Índice Bovespa e salvá-los em formato CSV.

Uso:
    python download_bovespa_data.py

Ou com parâmetros customizados:
    python download_bovespa_data.py --start 2020-01-01 --end 2024-12-31
"""

import argparse
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os


def download_bovespa_data(start_date: str = None, end_date: str = None,
                         output_path: str = None) -> pd.DataFrame:
    """
    Baixa dados históricos do Índice Bovespa.

    Args:
        start_date: Data inicial (formato: 'YYYY-MM-DD')
        end_date: Data final (formato: 'YYYY-MM-DD')
        output_path: Caminho para salvar o CSV

    Returns:
        DataFrame com os dados históricos
    """
    print("=" * 70)
    print("📥 DOWNLOAD DE DADOS DO ÍNDICE BOVESPA (^BVSP)")
    print("=" * 70)

    # Datas padrão: últimos 5 anos
    if not end_date:
        end_date = datetime.now().strftime('%Y-%m-%d')

    if not start_date:
        start_datetime = datetime.now() - timedelta(days=5*365)
        start_date = start_datetime.strftime('%Y-%m-%d')

    print(f"\n📅 Período: {start_date} até {end_date}")

    # Download dos dados
    print(f"\n🌐 Baixando dados do Yahoo Finance...")

    try:
        # Ticker do Índice Bovespa
        ticker = "^BVSP"

        # Download
        df = yf.download(ticker, start=start_date, end=end_date, progress=True)

        if df.empty:
            print("\n❌ Nenhum dado foi retornado. Verifique as datas.")
            return None

        # Renomear colunas para lowercase
        df.columns = [col.lower() for col in df.columns]

        # Resetar index (data vira coluna)
        df.reset_index(inplace=True)
        df.rename(columns={'index': 'date'}, inplace=True)

        # Informações
        print(f"\n✅ Download concluído!")
        print(f"   📊 Linhas: {len(df)}")
        print(f"   📋 Colunas: {', '.join(df.columns)}")
        print(f"   📅 Primeira data: {df['date'].min()}")
        print(f"   📅 Última data: {df['date'].max()}")

        # Salvar se caminho fornecido
        if output_path:
            # Criar diretório se não existir
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Salvar CSV
            df.to_csv(output_path, index=False)
            print(f"\n💾 Dados salvos em: {output_path}")

        # Exibir preview
        print("\n📊 Preview dos dados:")
        print(df.head(10).to_string())

        print("\n" + "=" * 70)
        print("✅ PROCESSO CONCLUÍDO COM SUCESSO!")
        print("=" * 70)

        return df

    except Exception as e:
        print(f"\n❌ Erro ao baixar dados: {e}")
        return None


def main():
    """
    Função principal para execução via linha de comando.
    """
    parser = argparse.ArgumentParser(
        description='Download de dados históricos do Índice Bovespa'
    )

    parser.add_argument(
        '--start',
        type=str,
        default=None,
        help='Data inicial (formato: YYYY-MM-DD). Padrão: 5 anos atrás'
    )

    parser.add_argument(
        '--end',
        type=str,
        default=None,
        help='Data final (formato: YYYY-MM-DD). Padrão: hoje'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='../data/bovespa_data.csv',
        help='Caminho para salvar o CSV. Padrão: ../data/bovespa_data.csv'
    )

    args = parser.parse_args()

    # Executar download
    df = download_bovespa_data(
        start_date=args.start,
        end_date=args.end,
        output_path=args.output
    )

    if df is not None:
        print(f"\n🎉 Dados prontos para uso!")
        print(f"   Execute o pipeline: python ../src/pipeline.py")


if __name__ == "__main__":
    main()
