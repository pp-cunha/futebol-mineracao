# -*- coding: utf-8 -*-
"""
regras_associacao.py

Tarefa de mineracao de dados: descoberta de padroes frequentes e regras de
associacao (algoritmo Apriori) sobre versoes discretizadas (categorizadas)
das estatisticas de desempenho dos times, com o objetivo de identificar
combinacoes de comportamento em campo associadas ao resultado da partida
(vitoria, empate ou derrota). Exemplo de pergunta respondida: "quais
combinacoes de posse de bola, finalizacoes e mando de campo aparecem com
mais frequencia junto de vitorias?".
"""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from preprocessamento import carrega_e_empilha


def discretiza(df):
    df = df.copy()
    df["posse_cat"] = pd.cut(df["posse"], bins=[0, 45, 55, 100],
                               labels=["posse_baixa", "posse_media", "posse_alta"])
    df["chutes_alvo_cat"] = pd.cut(df["chutes_alvo"], bins=[-1, 4, 7, 100],
                                     labels=["poucas_finalizacoes_no_alvo",
                                             "finalizacoes_no_alvo_medias",
                                             "muitas_finalizacoes_no_alvo"])
    df["precisao_cat"] = pd.cut(df["precisao_passe"], bins=[0, 75, 85, 100],
                                  labels=["precisao_baixa", "precisao_media", "precisao_alta"])
    df["mando_cat"] = df["mando"].map({"casa": "mandante", "fora": "visitante"})
    df["resultado_cat"] = df["resultado_time"]
    return df[["posse_cat", "chutes_alvo_cat", "precisao_cat", "mando_cat", "resultado_cat"]]


def monta_transacoes(df_cat):
    transacoes = df_cat.astype(str).values.tolist()
    te = TransactionEncoder()
    te_ary = te.fit(transacoes).transform(transacoes)
    return pd.DataFrame(te_ary, columns=te.columns_)


def minera_regras(df_binaria, min_support=0.05, min_confidence=0.6):
    frequentes = apriori(df_binaria, min_support=min_support, use_colnames=True)
    regras = association_rules(frequentes, metric="confidence", min_threshold=min_confidence)
    # foco em regras cujo consequente e o resultado da partida
    regras_resultado = regras[regras["consequents"].apply(
        lambda s: any(str(i).startswith(("vitoria", "derrota", "empate")) for i in s)
    )]
    regras_resultado = regras_resultado.sort_values("lift", ascending=False)
    return frequentes, regras_resultado


if __name__ == "__main__":
    df = carrega_e_empilha()
    df_cat = discretiza(df)
    df_bin = monta_transacoes(df_cat)

    frequentes, regras = minera_regras(df_bin, min_support=0.04, min_confidence=0.55)

    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    top = regras[cols].head(10).copy()
    top["antecedents"] = top["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    top["consequents"] = top["consequents"].apply(lambda s: ", ".join(sorted(s)))
    top.to_csv("resultados/top_regras_associacao.csv", index=False)

    print(f"Itemsets frequentes encontrados: {len(frequentes)}")
    print(f"Regras (consequente = resultado) encontradas: {len(regras)}\n")
    with pd.option_context("display.max_colwidth", 60):
        print(top.to_string(index=False))
