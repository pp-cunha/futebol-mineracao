# Mineração de Dados Aplicada ao Futebol

**Autores:** Victor Samuel, Pedro Paulo e Pedro Augusto

Aplicação prática desenvolvida para o Projeto Final da disciplina de Banco de
Dados II (UFU) sobre o tema **Mineração de Dados**, utilizando estatísticas
de partidas de futebol.

## O que a aplicação faz

1. **Geração da base de dados** (`src/gerar_dados.py`): cria uma base
   simulada de 132 partidas entre 12 times fictícios, com estatísticas por
   time (posse de bola, passes, precisão de passe, chutes, chutes no alvo,
   faltas, escanteios, cartões) e o placar de cada jogo.
2. **Pré-processamento** (`src/preprocessamento.py`): limpeza, transformação
   (uma linha por time por partida) e normalização Min-Max das variáveis.
3. **Agrupamento / Clustering** (`src/agrupamento.py`): aplica K-Means para
   descobrir estilos de jogo (posse de bola, contra-ataque, pressing alto)
   sem usar rótulos previamente definidos. Gera os gráficos do método do
   cotovelo e da projeção PCA dos clusters em `resultados/`.
4. **Regras de associação** (`src/regras_associacao.py`): discretiza as
   variáveis e aplica o algoritmo Apriori para encontrar padrões associados
   a vitória, empate ou derrota.
5. **Classificação supervisionada** (`src/classificacao.py`): treina um
   Random Forest para classificar retrospectivamente o resultado da partida
   a partir das estatísticas observadas, usado apenas como contraponto de
   comparação com as técnicas de mineração não supervisionada.

## Como executar

```bash
pip install -r requirements.txt
python src/main.py
```

Os resultados (gráficos e tabelas) são salvos na pasta `resultados/`.

## Estrutura

```
futebol-mineracao/
├── data/               # base gerada (partidas.csv, desempenho_times.csv)
├── resultados/         # gráficos e tabelas gerados pela mineração
├── src/
│   ├── gerar_dados.py
│   ├── preprocessamento.py
│   ├── agrupamento.py
│   ├── regras_associacao.py
│   ├── classificacao.py
│   └── main.py
└── requirements.txt
```

## Observação

O conjunto de dados é **simulado** (faixas estatísticas plausíveis para
fins didáticos), conforme permitido pelo enunciado do trabalho, e serve
apenas para demonstração das técnicas de mineração de dados.

## Verificação

Com as dependências instaladas, execute `python -m unittest discover -s tests -v`. Os testes geram dados em um diretório temporário e verificam partidas, placares e normalização.

O pipeline completo grava arquivos em `data/` e `resultados/` e pode substituir saídas existentes com os mesmos nomes. Preserve resultados importantes antes de executá-lo.

## Limite da avaliação supervisionada

A classificação é retrospectiva e usa dados simulados. Na implementação atual, a normalização é ajustada antes da divisão em treino e teste, e os dois registros de uma mesma partida podem cair em conjuntos diferentes. As métricas podem ser otimistas e não devem ser interpretadas como previsão independente de partidas futuras. Para uma avaliação independente, separe por partida antes de ajustar o pré-processamento e o modelo.
