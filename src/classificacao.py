# -*- coding: utf-8 -*-
"""
classificacao.py

Tarefa complementar de mineracao de dados supervisionada: classificacao
(Random Forest) para classificar retrospectivamente o resultado do time
(vitoria, empate ou derrota) a partir das estatisticas observadas na
propria partida. Esse modulo nao e
o foco central do artigo (que trata de Mineracao de Dados), mas ilustra,
de forma pratica, a fronteira entre a mineracao nao supervisionada
(clustering e regras de associacao) e o aprendizado supervisionado
discutido na secao de comparacao entre temas proximos.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, accuracy_score

from preprocessamento import carrega_e_empilha, normaliza

FEATURES = ["posse", "passes", "precisao_passe", "chutes", "chutes_alvo",
            "faltas", "escanteios"]


def treina_avalia():
    df = carrega_e_empilha()
    df_norm, _ = normaliza(df)

    X = df_norm[FEATURES]
    y = df_norm["resultado_time"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    baseline = DummyClassifier(strategy="most_frequent", random_state=42)
    baseline.fit(X_train, y_train)
    acc_baseline = accuracy_score(y_test, baseline.predict(X_test))

    clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    relatorio = classification_report(y_test, y_pred, zero_division=0)

    importancias = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(5.5, 4))
    importancias.plot(kind="barh", color="#2e6f95")
    plt.xlabel("Importância relativa (Random Forest)")
    plt.title("Importância das variáveis para classificar o resultado")
    plt.tight_layout()
    plt.savefig("resultados/importancia_variaveis.png", dpi=150)
    plt.close()

    return acc, acc_baseline, relatorio, importancias


if __name__ == "__main__":
    acc, acc_baseline, relatorio, importancias = treina_avalia()
    print(f"Acurácia baseline (classe majoritaria): {acc_baseline:.2%}")
    print(f"Acurácia Random Forest: {acc:.2%}\n")
    print(relatorio)
    print("\nImportância das variáveis:\n", importancias)
    with open("resultados/classificacao_relatorio.txt", "w") as f:
        f.write(f"Acurácia baseline: {acc_baseline:.2%}\n")
        f.write(f"Acurácia Random Forest: {acc:.2%}\n\n{relatorio}")
