import os, sys, csv, shutil, tempfile, subprocess, unittest

# Testes dos scripts da classificacao. Rodar da raiz do repositorio:
#   python -m unittest discover -s classificacao/scripts -v
# Uma mudanca de pasta ja fez 1_classificar.py e 4_dividir_dataset.py procurarem rotulos_corrigidos.csv e origem_ia.csv
# no lugar errado, e os dois paravam de usar esses arquivos sem dar erro.
AQUI = os.path.dirname(os.path.abspath(__file__))   # classificacao/scripts/
RAIZ = os.path.dirname(os.path.dirname(AQUI))


def rodar(*args):
    subprocess.run([sys.executable, *args], cwd=RAIZ, check=True, capture_output=True)


class Classificar(unittest.TestCase):
    def test_aplica_a_correcao_de_rotulos_corrigidos_csv(self):
        # 2026-09-15_08-33-12 tem 20 carros anotados (seria baixa-ocupacao), mas foi corrigida para meio-termo.
        # A anotacao dela esta incompleta, entao ela fica em dados/anotar/ (foto + rotulo parcial) ate ser arrumada.
        nome = "2026-09-15_08-33-12.jpg"
        tmp = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(tmp, "img"))
            os.makedirs(os.path.join(tmp, "rot"))
            shutil.copy2(os.path.join(RAIZ, "dados", "anotar", nome), os.path.join(tmp, "img"))
            shutil.copy2(os.path.join(RAIZ, "dados", "anotar", nome[:-4] + ".txt"), os.path.join(tmp, "rot"))
            shutil.copy2(os.path.join(RAIZ, "dados", "anotacoes", "obj.names"), os.path.join(tmp, "rot"))
            rodar(os.path.join("classificacao", "scripts", "dataset", "1_classificar.py"), os.path.join(tmp, "rot"), os.path.join(tmp, "img"), os.path.join(tmp, "out"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "out", "meio-termo", nome)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class DividirDataset(unittest.TestCase):
    def test_marca_imagem_de_ia_com_origem_fora_do_treino(self):
        # ia_004 saiu da 2026-09-15_08-06-39 (dados/origem_ia.csv). Unica foto real da classe, ela vai para o teste,
        # e o split.csv tem de registrar que a versao editada dela ficou no treino.
        tmp = tempfile.mkdtemp()
        try:
            cls = os.path.join(tmp, "cls")
            os.makedirs(os.path.join(cls, "meio-termo"))
            os.makedirs(os.path.join(cls, "baixa-ocupacao"))
            shutil.copy2(os.path.join(RAIZ, "classificacao", "imagens", "meio-termo", "2026-09-15_08-06-39.jpg"),
                         os.path.join(cls, "meio-termo"))
            shutil.copy2(os.path.join(RAIZ, "dados", "anotacoes", "imagens", "ia_004.jpg"),
                         os.path.join(cls, "baixa-ocupacao"))
            rodar(os.path.join("classificacao", "scripts", "dataset", "4_dividir_dataset.py"), cls, os.path.join(tmp, "out"), "0.25", "0.25", "0")
            linhas = {r["imagem"]: r for r in csv.DictReader(open(os.path.join(tmp, "out", "split.csv")))}
            self.assertEqual(linhas["ia_004.jpg"]["conjunto"], "train")
            self.assertEqual(linhas["ia_004.jpg"]["obs"],
                             "origem fora do treino: 2026-09-15_08-06-39")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
