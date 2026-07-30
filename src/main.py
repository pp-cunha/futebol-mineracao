# -*- coding: utf-8 -*-
"""
main.py

Executa o pipeline completo de mineracao de dados aplicado ao futebol:
1. Geracao/carga da base de partidas simuladas;
2. Pre-processamento (limpeza, transformacao, normalizacao);
3. Agrupamento (K-Means) para descoberta de estilos de jogo;
4. Mineracao de regras de associacao (Apriori) entre estatisticas e
   resultado da partida;
5. Classificacao (Random Forest) como contraponto supervisionado.

Uso:
    python src/main.py
"""

import os
import subprocess
import sys

PASSOS = [
    ("Gerando dataset simulado de partidas", "gerar_dados.py"),
    ("Pre-processando e empilhando desempenho por time", "preprocessamento.py"),
    ("Executando agrupamento (K-Means) de estilos de jogo", "agrupamento.py"),
    ("Minerando regras de associacao (Apriori)", "regras_associacao.py"),
    ("Treinando classificador supervisionado (Random Forest)", "classificacao.py"),
]


def main():
    src_dir = os.path.dirname(os.path.abspath(__file__))
    raiz_dir = os.path.abspath(os.path.join(src_dir, ".."))
    os.makedirs(os.path.join(raiz_dir, "resultados"), exist_ok=True)
    os.makedirs(os.path.join(raiz_dir, "data"), exist_ok=True)
    for titulo, script in PASSOS:
        print(f"\n{'=' * 70}\n{titulo}\n{'=' * 70}")
        subprocess.run([sys.executable, os.path.join(src_dir, script)],
                        cwd=raiz_dir, env={**os.environ, "PYTHONPATH": src_dir},
                        check=True)


if __name__ == "__main__":
    main()
