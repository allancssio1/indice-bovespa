"""
Script de Teste de Instalação

Verifica se todas as dependências estão instaladas corretamente
e se o ambiente está pronto para executar o pipeline.

Uso:
    python test_installation.py
"""

import sys
from typing import List, Tuple


def test_imports() -> List[Tuple[str, bool, str]]:
    """
    Testa a importação de todas as dependências necessárias.

    Returns:
        Lista de tuplas (pacote, sucesso, versão/erro)
    """
    results = []

    # Core packages
    packages = [
        ('numpy', 'np'),
        ('pandas', 'pd'),
        ('sklearn', 'scikit-learn'),
        ('matplotlib.pyplot', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('tensorflow', 'tensorflow'),
        ('keras', 'keras'),
    ]

    for package, display_name in packages:
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'unknown')
            results.append((display_name, True, version))
        except ImportError as e:
            results.append((display_name, False, str(e)))

    return results


def test_project_structure() -> List[Tuple[str, bool]]:
    """
    Verifica se a estrutura de diretórios do projeto está correta.

    Returns:
        Lista de tuplas (diretório, existe)
    """
    import os

    base_dir = '/home/allan-cassio/Desktop/estudos/mi-service/py'
    required_dirs = [
        'data',
        'models',
        'output',
        'src',
        'scripts',
        'notebooks'
    ]

    results = []
    for dir_name in required_dirs:
        dir_path = os.path.join(base_dir, dir_name)
        exists = os.path.exists(dir_path) and os.path.isdir(dir_path)
        results.append((dir_name, exists))

    return results


def test_project_files() -> List[Tuple[str, bool]]:
    """
    Verifica se os arquivos principais do projeto existem.

    Returns:
        Lista de tuplas (arquivo, existe)
    """
    import os

    base_dir = '/home/allan-cassio/Desktop/estudos/mi-service/py'
    required_files = [
        'src/preprocessing.py',
        'src/model_training.py',
        'src/model_evaluation.py',
        'src/pipeline.py',
        'src/__init__.py',
        'requirements.txt',
        'README.md',
        'QUICK_START.md'
    ]

    results = []
    for file_name in required_files:
        file_path = os.path.join(base_dir, file_name)
        exists = os.path.exists(file_path) and os.path.isfile(file_path)
        results.append((file_name, exists))

    return results


def test_project_modules() -> List[Tuple[str, bool, str]]:
    """
    Testa a importação dos módulos do projeto.

    Returns:
        Lista de tuplas (módulo, sucesso, mensagem)
    """
    import os
    sys.path.insert(0, '/home/allan-cassio/Desktop/estudos/mi-service/py/src')

    modules = [
        'preprocessing',
        'model_training',
        'model_evaluation',
        'pipeline'
    ]

    results = []
    for module_name in modules:
        try:
            __import__(module_name)
            results.append((module_name, True, "OK"))
        except Exception as e:
            results.append((module_name, False, str(e)[:50]))

    return results


def print_section(title: str, char: str = "=") -> None:
    """Imprime um cabeçalho de seção."""
    width = 70
    print("\n" + char * width)
    print(f"{title:^{width}}")
    print(char * width)


def main():
    """Função principal para executar todos os testes."""
    print_section("🔍 TESTE DE INSTALAÇÃO - ML BOVESPA", "█")

    # 1. Testar imports de dependências
    print_section("📦 Verificando Dependências Python")
    import_results = test_imports()

    all_imports_ok = True
    for package, success, info in import_results:
        status = "✅" if success else "❌"
        if success:
            print(f"{status} {package:20} v{info}")
        else:
            print(f"{status} {package:20} ERRO: {info[:40]}")
            all_imports_ok = False

    # 2. Testar estrutura de diretórios
    print_section("📁 Verificando Estrutura de Diretórios")
    dir_results = test_project_structure()

    all_dirs_ok = True
    for dir_name, exists in dir_results:
        status = "✅" if exists else "❌"
        print(f"{status} {dir_name}/")
        if not exists:
            all_dirs_ok = False

    # 3. Testar arquivos principais
    print_section("📄 Verificando Arquivos do Projeto")
    file_results = test_project_files()

    all_files_ok = True
    for file_name, exists in file_results:
        status = "✅" if exists else "❌"
        print(f"{status} {file_name}")
        if not exists:
            all_files_ok = False

    # 4. Testar módulos do projeto
    print_section("🐍 Verificando Módulos Python do Projeto")
    module_results = test_project_modules()

    all_modules_ok = True
    for module_name, success, msg in module_results:
        status = "✅" if success else "❌"
        print(f"{status} {module_name:20} {msg}")
        if not success:
            all_modules_ok = False

    # Resumo final
    print_section("📊 RESUMO DOS TESTES")

    print(f"\n{'Categoria':<30} {'Status':<10}")
    print("-" * 40)
    print(f"{'Dependências Python':<30} {'✅ OK' if all_imports_ok else '❌ FALHA':<10}")
    print(f"{'Estrutura de Diretórios':<30} {'✅ OK' if all_dirs_ok else '❌ FALHA':<10}")
    print(f"{'Arquivos do Projeto':<30} {'✅ OK' if all_files_ok else '❌ FALHA':<10}")
    print(f"{'Módulos do Projeto':<30} {'✅ OK' if all_modules_ok else '❌ FALHA':<10}")

    # Resultado final
    all_ok = all_imports_ok and all_dirs_ok and all_files_ok and all_modules_ok

    print_section("🎯 RESULTADO FINAL")

    if all_ok:
        print("\n✅ TODOS OS TESTES PASSARAM!")
        print("\n🚀 Seu ambiente está pronto para usar!")
        print("\nPróximos passos:")
        print("   1. Baixar dados: cd scripts && python download_bovespa_data.py")
        print("   2. Executar pipeline: cd ../src && python pipeline.py")
    else:
        print("\n❌ ALGUNS TESTES FALHARAM!")
        print("\n🔧 Ações recomendadas:")

        if not all_imports_ok:
            print("   1. Instalar dependências: pip install -r requirements.txt")

        if not all_dirs_ok or not all_files_ok:
            print("   2. Verificar se todos os arquivos foram baixados corretamente")

        if not all_modules_ok:
            print("   3. Verificar erros de sintaxe nos módulos Python")

    print("\n" + "=" * 70)

    # Exit code
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
