import os, sys, csv, shutil, tempfile, subprocess, unittest

# Testes dos scripts da classificacao. Rodar da raiz do repositorio:
#   python -m unittest discover -s scripts -v
# O commit que moveu os scripts para scripts/ fez classify.py e split.py procurarem rotulos_corrigidos.csv e
# extras/origem_ia.csv dentro de scripts/, e os dois paravam de usar esses arquivos sem dar erro.
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)


def rodar(*args):
    subprocess.run([sys.executable, *args], cwd=RAIZ, check=True, capture_output=True)


class Classify(unittest.TestCase):
    def test_aplica_a_correcao_de_rotulos_corrigidos_csv(self):
        # 08.33.12 tem 20 carros anotados (seria baixa-ocupacao), mas foi corrigida para meio-termo
        nome = "WhatsApp Image 2026-09-15 at 08.33.12.jpeg"
        tmp = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(tmp, "img"))
            shutil.copy2(os.path.join(RAIZ, "dados", "anotacoes", "imagens", nome), os.path.join(tmp, "img"))
            rodar(os.path.join("scripts", "classify.py"), os.path.join("dados", "anotacoes"), os.path.join(tmp, "img"), os.path.join(tmp, "out"))
            self.assertTrue(os.path.exists(os.path.join(tmp, "out", "meio-termo", nome)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Split(unittest.TestCase):
    def test_marca_imagem_de_ia_com_origem_fora_do_treino(self):
        # gerada_image004 saiu da 08.06.39 (dados/extras/origem_ia.csv). Unica foto real da classe, ela vai para o teste,
        # e o split.csv tem de registrar que a versao editada dela ficou no treino.
        tmp = tempfile.mkdtemp()
        try:
            cls = os.path.join(tmp, "cls")
            os.makedirs(os.path.join(cls, "meio-termo"))
            os.makedirs(os.path.join(cls, "baixa-ocupacao"))
            shutil.copy2(os.path.join(RAIZ, "classificacao", "imagens", "meio-termo", "WhatsApp Image 2026-09-15 at 08.06.39.jpeg"),
                         os.path.join(cls, "meio-termo"))
            shutil.copy2(os.path.join(RAIZ, "dados", "extras", "baixa-ocupacao", "gerada_image004.jpeg"),
                         os.path.join(cls, "baixa-ocupacao"))
            rodar(os.path.join("scripts", "split.py"), cls, os.path.join(tmp, "out"), "0.25", "0.25", "0")
            linhas = {r["imagem"]: r for r in csv.DictReader(open(os.path.join(tmp, "out", "split.csv")))}
            self.assertEqual(linhas["gerada_image004.jpeg"]["conjunto"], "train")
            self.assertEqual(linhas["gerada_image004.jpeg"]["obs"],
                             "origem fora do treino: WhatsApp Image 2026-09-15 at 08.06.39")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
