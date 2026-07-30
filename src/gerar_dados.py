# -*- coding: utf-8 -*-
"""
gerar_dados.py

Gera um conjunto de dados simulado de partidas de futebol, com estatisticas
por time em cada partida (posse de bola, chutes, chutes no alvo, passes,
precisao de passe, faltas, escanteios, cartoes) e o resultado da partida.

A simulacao segue distribuicoes plausiveis com base em estatisticas
tipicas do futebol profissional (ex.: posse de bola entre 35% e 65%,
media de ~12 finalizacoes por jogo, etc.), permitindo o uso didatico do
conjunto para mineracao de dados sem depender de acesso externo a bases
publicas.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

TIMES = [
    "Atletico Rio", "Vasco da Serra", "Flamante FC", "Corinthia United",
    "Palmeiras Sul", "Gremio Norte", "Internacional Verde", "Santos Praia",
    "Botafogo Estrela", "Fluminense Azul", "Cruzeiro Minas", "Sport Nordeste",
]

N_RODADAS = 22  # rodadas simuladas com confrontos sorteados

# Mapeamento fixo para garantir reprodutibilidade.
# Evita o uso de hash(), que pode mudar entre execucoes do Python.
ESTILO_POR_TIME = {
    "Atletico Rio": "pressing_alto",
    "Botafogo Estrela": "contra_ataque",
    "Corinthia United": "pressing_alto",
    "Cruzeiro Minas": "contra_ataque",
    "Flamante FC": "pressing_alto",
    "Fluminense Azul": "posse_de_bola",
    "Gremio Norte": "pressing_alto",
    "Internacional Verde": "posse_de_bola",
    "Palmeiras Sul": "contra_ataque",
    "Santos Praia": "posse_de_bola",
    "Sport Nordeste": "contra_ataque",
    "Vasco da Serra": "pressing_alto",
}


def simula_estilo(time):
    """Define um estilo latente de jogo para cada time.

    Esse estilo influencia as estatisticas geradas, mas nao e informado
    ao algoritmo de clustering. Assim, o agrupamento deve encontrar os
    perfis a partir dos dados observaveis.
    """
    return ESTILO_POR_TIME[time]


PERFIL = {
    "posse_de_bola": dict(posse=(58, 6), passes=(560, 60), precisao=(87, 4),
                            chutes=(14, 3), chutes_alvo=(6, 2)),
    "contra_ataque": dict(posse=(42, 5), passes=(340, 40), precisao=(78, 5),
                            chutes=(10, 3), chutes_alvo=(5, 2)),
    "pressing_alto": dict(posse=(50, 6), passes=(430, 50), precisao=(82, 4),
                            chutes=(15, 4), chutes_alvo=(7, 2)),
}


def gera_estatisticas(estilo):
    p = PERFIL[estilo]
    posse = np.clip(RNG.normal(*p["posse"]), 28, 72)
    passes = max(150, RNG.normal(*p["passes"]))
    precisao = np.clip(RNG.normal(*p["precisao"]), 55, 95)
    chutes = max(2, RNG.normal(*p["chutes"]))
    chutes_alvo = max(0, min(chutes, RNG.normal(*p["chutes_alvo"])))
    faltas = max(4, RNG.normal(13, 3))
    escanteios = max(0, RNG.normal(5, 2))
    cartoes_amarelos = RNG.poisson(2.1)
    cartoes_vermelhos = 1 if RNG.random() < 0.06 else 0
    return dict(posse=posse, passes=passes, precisao=precisao, chutes=chutes,
                chutes_alvo=chutes_alvo, faltas=faltas, escanteios=escanteios,
                cartoes_amarelos=cartoes_amarelos,
                cartoes_vermelhos=cartoes_vermelhos)


def simula_gols(stats_mandante, stats_visitante):
    """Gols simulados via processo de Poisson cuja taxa depende de
    finalizacoes no alvo, precisao de passe e mando de campo (vantagem
    tipica do mandante)."""
    lam_m = 0.28 * stats_mandante["chutes_alvo"] + 0.15 + 0.35  # vantagem de mando
    lam_v = 0.24 * stats_visitante["chutes_alvo"] + 0.10
    gols_m = RNG.poisson(max(lam_m, 0.1))
    gols_v = RNG.poisson(max(lam_v, 0.1))
    return int(gols_m), int(gols_v)


def main():
    linhas = []
    partida_id = 1
    for rodada in range(1, N_RODADAS + 1):
        times_embaralhados = list(TIMES)
        RNG.shuffle(times_embaralhados)
        pares = list(zip(times_embaralhados[::2], times_embaralhados[1::2]))
        for mandante, visitante in pares:
            estilo_m = simula_estilo(mandante)
            estilo_v = simula_estilo(visitante)
            st_m = gera_estatisticas(estilo_m)
            st_v = gera_estatisticas(estilo_v)
            # ajusta posse para somar ~100
            soma = st_m["posse"] + st_v["posse"]
            st_m["posse"] = round(100 * st_m["posse"] / soma, 1)
            st_v["posse"] = round(100 * st_v["posse"] / soma, 1)
            gm, gv = simula_gols(st_m, st_v)
            if gm > gv:
                resultado = "vitoria_mandante"
            elif gm < gv:
                resultado = "vitoria_visitante"
            else:
                resultado = "empate"
            linhas.append(dict(
                partida_id=partida_id, rodada=rodada,
                mandante=mandante, visitante=visitante,
                estilo_mandante=estilo_m, estilo_visitante=estilo_v,
                posse_mandante=st_m["posse"], posse_visitante=st_v["posse"],
                passes_mandante=round(st_m["passes"]), passes_visitante=round(st_v["passes"]),
                precisao_passe_mandante=round(st_m["precisao"], 1),
                precisao_passe_visitante=round(st_v["precisao"], 1),
                chutes_mandante=round(st_m["chutes"]), chutes_visitante=round(st_v["chutes"]),
                chutes_alvo_mandante=round(st_m["chutes_alvo"]),
                chutes_alvo_visitante=round(st_v["chutes_alvo"]),
                faltas_mandante=round(st_m["faltas"]), faltas_visitante=round(st_v["faltas"]),
                escanteios_mandante=round(st_m["escanteios"]),
                escanteios_visitante=round(st_v["escanteios"]),
                cartoes_amarelos_mandante=st_m["cartoes_amarelos"],
                cartoes_amarelos_visitante=st_v["cartoes_amarelos"],
                cartoes_vermelhos_mandante=st_m["cartoes_vermelhos"],
                cartoes_vermelhos_visitante=st_v["cartoes_vermelhos"],
                gols_mandante=gm, gols_visitante=gv, resultado=resultado,
            ))
            partida_id += 1

    df = pd.DataFrame(linhas)
    df.to_csv("data/partidas.csv", index=False)
    print(f"Dataset gerado com {len(df)} partidas -> data/partidas.csv")


if __name__ == "__main__":
    main()
