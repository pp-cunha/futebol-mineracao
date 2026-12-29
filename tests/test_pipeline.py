"""Verificações das entradas e transformações centrais do pipeline."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import pandas as pd

from preprocessamento import COLUNAS_NUMERICAS, carrega_e_empilha, normaliza


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        raiz_temporaria = Path(cls.tmp.name)
        (raiz_temporaria / "data").mkdir()
        subprocess.run(
            [sys.executable, str(RAIZ / "src" / "gerar_dados.py")],
            cwd=raiz_temporaria,
            check=True,
            capture_output=True,
            text=True,
        )
        cls.partidas = pd.read_csv(raiz_temporaria / "data" / "partidas.csv")
        cls.desempenhos = carrega_e_empilha(raiz_temporaria / "data" / "partidas.csv")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cada_partida_gera_dois_desempenhos_complementares(self):
        self.assertEqual(len(self.partidas), 132)
        self.assertEqual(len(self.desempenhos), 264)
        for _, jogo in self.desempenhos.groupby("partida_id"):
            self.assertEqual(set(jogo["mando"]), {"casa", "fora"})
            casa = jogo.loc[jogo["mando"] == "casa"].iloc[0]
            fora = jogo.loc[jogo["mando"] == "fora"].iloc[0]
            self.assertEqual(casa["time"], fora["adversario"])
            self.assertEqual(casa["gols_pro"], fora["gols_contra"])
            self.assertEqual(casa["gols_contra"], fora["gols_pro"])

    def test_resultados_correspondem_aos_placares(self):
        for linha in self.desempenhos.itertuples():
            esperado = ("vitoria" if linha.gols_pro > linha.gols_contra else
                        "derrota" if linha.gols_pro < linha.gols_contra else "empate")
            self.assertEqual(linha.resultado_time, esperado)

    def test_normalizacao_preserva_dados_de_entrada(self):
        original = self.desempenhos.copy(deep=True)
        normalizado, _ = normaliza(self.desempenhos)
        pd.testing.assert_frame_equal(self.desempenhos, original)
        # Arredondamentos de ponto flutuante podem ultrapassar os limites por epsilon.
        self.assertTrue(normalizado[COLUNAS_NUMERICAS].ge(-1e-12).all().all())
        self.assertTrue(normalizado[COLUNAS_NUMERICAS].le(1 + 1e-12).all().all())
        pd.testing.assert_series_equal(normalizado["resultado_time"], original["resultado_time"])


if __name__ == "__main__":
    unittest.main()

