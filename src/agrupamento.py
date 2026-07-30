# -*- coding: utf-8 -*-
"""
agrupamento.py

Tarefa de mineracao de dados nao supervisionada: agrupamento (clustering)
com K-Means para descobrir, exclusivamente a partir das estatisticas de
jogo (posse, passes, precisao de passe, chutes, chutes no alvo), possiveis
"estilos de jogo" latentes dos times, sem usar rotulos previos.

Tambem gera o grafico do metodo do cotovelo (elbow method) para justificar
a escolha de k e um grafico de dispersao (PCA 2D) dos agrupamentos
encontrados.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from preprocessamento import carrega_e_empilha, normaliza, COLUNAS_NUMERICAS

FEATURES_ESTILO = ["posse", "passes", "precisao_passe", "chutes", "chutes_alvo"]


def metodo_cotovelo(X, k_max=8):
    inercias = []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X)
        inercias.append(km.inertia_)
    plt.figure(figsize=(5, 4))
    plt.plot(range(1, k_max + 1), inercias, marker="o")
    plt.xlabel("Número de clusters (k)")
    plt.ylabel("Inércia (soma das distâncias quadráticas)")
    plt.title("Método do Cotovelo")
    plt.tight_layout()
    plt.savefig("resultados/cotovelo.png", dpi=150)
    plt.close()
    return inercias


def executa_kmeans(df_norm, k=3):
    X = df_norm[FEATURES_ESTILO].values
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    rotulos = km.fit_predict(X)
    df_norm = df_norm.copy()
    df_norm["cluster"] = rotulos

    # visualizacao em 2D via PCA
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    plt.figure(figsize=(5, 4))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=rotulos, cmap="viridis", alpha=0.7)
    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.title(f"Agrupamento de estilos de jogo (k={k})")
    plt.legend(*scatter.legend_elements(), title="Cluster")
    plt.tight_layout()
    plt.savefig("resultados/clusters_pca.png", dpi=150)
    plt.close()

    return df_norm, km


def perfil_dos_clusters(df_original, df_com_cluster):
    df_original = df_original.copy()
    df_original["cluster"] = df_com_cluster["cluster"].values
    perfil = df_original.groupby("cluster")[FEATURES_ESTILO].mean().round(1)
    return perfil


if __name__ == "__main__":
    df = carrega_e_empilha()
    df_norm, _ = normaliza(df)

    metodo_cotovelo(df_norm[FEATURES_ESTILO].values)
    df_clusters, modelo = executa_kmeans(df_norm, k=3)
    perfil = perfil_dos_clusters(df, df_clusters)

    print("Perfil médio (valores reais) de cada cluster encontrado:\n")
    print(perfil)
    perfil.to_csv("resultados/perfil_clusters.csv")

    # times mais associados a cada cluster (moda do cluster por time)
    df["cluster"] = df_clusters["cluster"].values
    moda_por_time = df.groupby("time")["cluster"].agg(lambda s: s.value_counts().idxmax())
    moda_por_time.to_csv("resultados/cluster_por_time.csv")
    print("\nCluster predominante por time:\n")
    print(moda_por_time)
