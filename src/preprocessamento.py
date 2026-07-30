# -*- coding: utf-8 -*-
"""
preprocessamento.py

Etapa de pre-processamento (limpeza, transformacao e integracao) do
processo de KDD (Knowledge Discovery in Databases). Converte o dataset de
partidas (uma linha por partida, com colunas de mandante/visitante) em um
dataset "por desempenho de time em uma partida" (uma linha por time por
partida), realiza normalizacao (Min-Max) das variaveis numericas e cria a
variavel categorica-alvo "resultado_time" (vitoria/empate/derrota) usada
tanto na mineracao de regras de associacao quanto na classificacao.
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

COLUNAS_NUMERICAS = [
    "posse", "passes", "precisao_passe", "chutes", "chutes_alvo",
    "faltas", "escanteios", "cartoes_amarelos", "cartoes_vermelhos",
]


def carrega_e_empilha(caminho_csv="data/partidas.csv"):
    df = pd.read_csv(caminho_csv)

    def extrai(lado):
        oposto = "visitante" if lado == "mandante" else "mandante"
        sub = pd.DataFrame({
            "partida_id": df["partida_id"],
            "time": df[lado],
            "adversario": df[oposto],
            "mando": "casa" if lado == "mandante" else "fora",
            "posse": df[f"posse_{lado}"],
            "passes": df[f"passes_{lado}"],
            "precisao_passe": df[f"precisao_passe_{lado}"],
            "chutes": df[f"chutes_{lado}"],
            "chutes_alvo": df[f"chutes_alvo_{lado}"],
            "faltas": df[f"faltas_{lado}"],
            "escanteios": df[f"escanteios_{lado}"],
            "cartoes_amarelos": df[f"cartoes_amarelos_{lado}"],
            "cartoes_vermelhos": df[f"cartoes_vermelhos_{lado}"],
            "gols_pro": df[f"gols_{lado}"],
            "gols_contra": df[f"gols_{oposto}"],
        })
        return sub

    empilhado = pd.concat([extrai("mandante"), extrai("visitante")], ignore_index=True)

    def classifica(row):
        if row["gols_pro"] > row["gols_contra"]:
            return "vitoria"
        elif row["gols_pro"] < row["gols_contra"]:
            return "derrota"
        return "empate"

    empilhado["resultado_time"] = empilhado.apply(classifica, axis=1)

    # tratamento de valores ausentes (nao ha, mas mantemos a etapa por
    # completude metodologica do pipeline de KDD)
    empilhado = empilhado.dropna().reset_index(drop=True)

    return empilhado


def normaliza(df):
    scaler = MinMaxScaler()
    df_norm = df.copy()
    df_norm[COLUNAS_NUMERICAS] = scaler.fit_transform(df[COLUNAS_NUMERICAS])
    return df_norm, scaler


if __name__ == "__main__":
    df = carrega_e_empilha()
    df_norm, _ = normaliza(df)
    df.to_csv("data/desempenho_times.csv", index=False)
    print("Base por desempenho de time gerada:", df.shape)
    print(df["resultado_time"].value_counts())
