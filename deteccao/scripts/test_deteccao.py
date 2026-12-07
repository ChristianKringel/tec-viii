import os, re, sys, csv, glob, json, shutil, tempfile, subprocess, unittest, importlib.util

# Testes do pipeline de detecção. Rodar da raiz do repositório:
#   python -m unittest discover -s deteccao/scripts -v
# Os testes que precisam da ultralytics ou do opencv são pulados se eles não estiverem instalados.
AQUI = os.path.dirname(os.path.abspath(__file__))   # deteccao/scripts/
DETECCAO = os.path.dirname(AQUI)
RAIZ = os.path.dirname(DETECCAO)
sys.path.insert(0, AQUI)
import comum  # noqa: E402

TEM_CV2 = importlib.util.find_spec("cv2") is not None
TEM_YOLO = importlib.util.find_spec("ultralytics") is not None
NOMES = ["carro", "suv_picape", "moto", "vaga_livre"]   # o dados/anotacoes/obj.names


class DiaDaFoto(unittest.TestCase):
    def test_nome_padrao(self):
        self.assertEqual(comum.dia_da_foto("2026-09-15_08-04-10_1"), "2026-09-15")
        self.assertEqual(comum.dia_da_foto("2026-10-20_09-36-13"), "2026-10-20")

    def test_sem_data_e_erro(self):
        for nome in ("foto_qualquer", "ia_007", "WhatsApp Image 2026-09-15 at 08.04.10"):
            with self.assertRaises(ValueError, msg=nome):
                comum.dia_da_foto(nome)


class OrigemInpainting(unittest.TestCase):
    def test_nomes(self):
        casos = {
            "2026-09-15_08-04-10_inpainting_baixa": "2026-09-15_08-04-10",
            "2026-09-07_15-13-08_1_inpainting_meio": "2026-09-07_15-13-08_1",
            "2026-09-15_08-27-31_inpainting_baixa_v2": "2026-09-15_08-27-31",
            "ia_001": None,
            "2026-09-15_08-04-10": None,
        }
        for stem, esperado in casos.items():
            self.assertEqual(comum.origem_inpainting(stem), esperado, stem)


class EhSintetica(unittest.TestCase):
    def test_nomes(self):
        casos = {
            "2026-09-15_08-04-10_inpainting_baixa": True,
            "2026-09-15_08-27-31_inpainting_baixa_v2.jpg": True,
            "ia_007": True,
            "ia_001.png": True,
            "2026-09-15_08-04-10_1": False,
            "2026-10-20_09-36-13.jpg": False,
        }
        for nome, esperado in casos.items():
            self.assertEqual(comum.eh_sintetica(nome), esperado, nome)


class EscolherDivisao(unittest.TestCase):
    def test_otimo_exato(self):
        self.assertEqual(comum.escolher_divisao({"A": 50, "B": 20, "C": 30}),
                         {"A": "train", "B": "val", "C": "test"})

    def test_varios_grupos_no_mesmo_conjunto(self):
        self.assertEqual(comum.escolher_divisao({"d1": 40, "d2": 10, "d3": 20, "d4": 30}),
                         {"d1": "train", "d2": "train", "d3": "val", "d4": "test"})

    def test_nenhum_conjunto_vazio(self):
        r = comum.escolher_divisao({"A": 90, "B": 5, "C": 5})
        self.assertEqual(r["A"], "train")
        self.assertEqual(sorted(r.values()), ["test", "train", "val"])


class LimparRotulos(unittest.TestCase):
    def limpar(self, linhas):
        return comum.limpar_rotulos(linhas, NOMES, 1600, 1200)

    def test_so_carro_fica(self):
        ok, desc = self.limpar(["0 0.5 0.5 0.1 0.1", "2 0.2 0.2 0.05 0.05"])
        self.assertEqual(ok, ["0 0.5 0.5 0.1 0.1"])
        self.assertEqual(len(desc), 1)

    def test_carro_e_remapeado_para_0(self):
        ok, _ = comum.limpar_rotulos(["1 0.5 0.5 0.1 0.1"], ["moto", "carro"], 1600, 1200)
        self.assertEqual(ok, ["0 0.5 0.5 0.1 0.1"])

    def test_caixa_minuscula_sai(self):
        ok, desc = self.limpar(["0 0.435937 0.540833 0.000625 0.001667",   # 1 x 2 px: o clique acidental do 2026-09-15_08-27-30
                                "0 0.9 0.9 0.003125 0.004167",            # 5 x 5 px: carro bem pequeno, fica
                                "0 0.5 0.5 0.1 0.1"])
        self.assertEqual(ok, ["0 0.9 0.9 0.003125 0.004167", "0 0.5 0.5 0.1 0.1"])
        self.assertEqual(len(desc), 1)

    def test_duplicada_sai_e_vizinhas_ficam(self):
        ok, desc = self.limpar(["0 0.5 0.5 0.1 0.1",      # carro
                                "0 0.5005 0.5 0.1 0.1",   # a mesma caixa de novo (IoU 0,99): sai
                                "0 0.5333 0.5 0.1 0.1",   # vizinho encostado (IoU 0,5): fica
                                "0 0.7 0.5 0.1 0.1"])     # outro carro
        self.assertEqual(ok, ["0 0.5 0.5 0.1 0.1", "0 0.5333 0.5 0.1 0.1", "0 0.7 0.5 0.1 0.1"])
        self.assertEqual(len(desc), 1)

    def test_linha_em_branco_e_ignorada(self):
        self.assertEqual(self.limpar(["0 0.5 0.5 0.1 0.1", ""]), (["0 0.5 0.5 0.1 0.1"], []))

    def test_linha_malformada_e_erro(self):
        with self.assertRaises(ValueError):
            self.limpar(["0 0.5 0.5 0.1"])

    def test_classe_desconhecida_e_erro(self):
        with self.assertRaises(ValueError):
            self.limpar(["7 0.5 0.5 0.1 0.1"])


class Casar(unittest.TestCase):
    def test_acerto_falso_positivo_e_perdido(self):
        gt = [(0, 0, 10, 10), (20, 0, 30, 10)]
        pred = [((0, 0, 10, 10), 0.9), ((100, 100, 110, 110), 0.8)]
        self.assertEqual(comum.casar(gt, pred), ([(0, 0)], [1], [1]))

    def test_mais_confiante_casa_primeiro(self):
        gt = [(0, 0, 10, 10)]
        pred = [((0, 0, 10, 6), 0.5),    # IoU 0,6, menos confiante
                ((0, 0, 10, 9), 0.95)]   # IoU 0,9, mais confiante
        self.assertEqual(comum.casar(gt, pred), ([(1, 0)], [0], []))

    def test_limiar_de_iou(self):
        gt = [(0, 0, 10, 10)]
        self.assertEqual(comum.casar(gt, [((0, 0, 10, 5), 0.9)]), ([(0, 0)], [], []))    # IoU 0,50: acerto
        self.assertEqual(comum.casar(gt, [((0, 0, 10, 4.9), 0.9)]), ([], [0], [0]))      # IoU 0,49: erro

    def test_cada_caixa_real_casa_uma_vez(self):
        gt = [(0, 0, 10, 10)]
        pred = [((0, 0, 10, 10), 0.9), ((0, 0, 10, 10), 0.8)]
        self.assertEqual(comum.casar(gt, pred), ([(0, 0)], [1], []))


class EscolherConf(unittest.TestCase):
    def test_menor_erro_de_contagem(self):
        contagens = [(3, [0.9, 0.8, 0.7, 0.2]), (2, [0.95, 0.6, 0.3])]
        # conf 0,25: contagens 3 e 3 (erro médio 0,5); conf 0,5: 3 e 2 (erro 0)
        self.assertEqual(comum.escolher_conf(contagens, [0.25, 0.5]), (0.5, 0.0))

    def test_empate_fica_com_o_menor_limiar(self):
        self.assertEqual(comum.escolher_conf([(1, [0.9])], [0.3, 0.6]), (0.3, 0.0))


class ClasseOcupacao(unittest.TestCase):
    def test_limites_iguais_aos_do_classificar(self):
        casos = {0: "baixa-ocupacao", 24: "baixa-ocupacao", 25: "meio-termo", 35: "meio-termo", 36: "alta-ocupacao"}
        for n, c in casos.items():
            self.assertEqual(comum.classe_ocupacao(n), c, n)


EXPS = {   # nome: (dimensão, mudanças no treino, mudanças nos dados)
    "base": (None, {}, {}),
    "img960": ("imgsz", {"imgsz": 960, "batch": 8}, {}),
    "img1280": ("imgsz", {"imgsz": 1280, "batch": 8}, {}),
    "modelo_s": ("modelo", {"model": "yolo26s.pt"}, {}),
    "clahe": ("preproc", {}, {"preproc": "clahe"}),
    "so_reais": ("dados", {}, {"dados": "reais"}),
}


class Combinar(unittest.TestCase):
    def test_fica_o_melhor_de_cada_dimensao_acima_do_ruido(self):
        notas = {"base": [0.50, 0.52, 0.51],        # média 0,51, desvio 0,01
                 "img960": [0.55, 0.56, 0.57],      # +0,05: melhorou
                 "img1280": [0.58, 0.59, 0.60],     # +0,08: melhor que o 960, na mesma dimensão
                 "modelo_s": [0.51, 0.515, 0.52],   # +0,005: dentro do ruído, sai
                 "clahe": [0.53, 0.55, 0.57],       # +0,04 com desvio 0,02: fica
                 "so_reais": [0.40, 0.42, 0.41]}    # piorou
        treino, dados, escolhidos = comum.combinar(notas, EXPS)
        self.assertEqual(treino, {"imgsz": 1280, "batch": 8})
        self.assertEqual(dados, {"preproc": "clahe"})
        self.assertEqual(sorted(escolhidos), ["clahe", "img1280"])

    def test_nada_melhora_fica_a_base(self):
        notas = {"base": [0.5, 0.5], "img960": [0.49, 0.5], "clahe": [0.5, 0.5]}
        self.assertEqual(comum.combinar(notas, EXPS), ({}, {}, []))


class SementesComuns(unittest.TestCase):
    def test_busca_interrompida_compara_todos_nas_sementes_que_todos_tem(self):
        # o 2_treinar.py roda semente por semente: parou no meio da semente 1, a base já tem a 1 e os outros não
        self.assertEqual(comum.sementes_comuns({"base": {0, 1}, "img960": {0}, "clahe": {0}}, EXPS), {0})

    def test_final_incompleto_nao_reduz_a_comparacao(self):
        self.assertEqual(comum.sementes_comuns({"base": {0, 1, 2}, "clahe": {0, 1, 2}, "final": {0}}, EXPS), {0, 1, 2})


class Motivo(unittest.TestCase):
    def test_explica_cada_decisao_da_busca(self):
        notas = {"base": [0.50, 0.52, 0.51], "img960": [0.55, 0.56, 0.57], "img1280": [0.58, 0.59, 0.60],
                 "modelo_s": [0.51, 0.515, 0.52], "clahe": [0.53, 0.55, 0.57], "so_reais": [0.40, 0.42, 0.41],
                 "final": [0.60, 0.61, 0.62]}
        escolhidos = comum.combinar(notas, EXPS)[2]
        esperado = {"base": "referência",
                    "img1280": "melhorou além do ruído: entra no final",
                    "clahe": "melhorou além do ruído: entra no final",
                    "img960": "melhorou além do ruído, mas outro da mesma dimensão foi melhor",
                    "modelo_s": "melhora dentro do ruído entre sementes",
                    "so_reais": "não melhorou",
                    "final": "combinação: clahe + img1280"}
        for nome, texto in esperado.items():
            self.assertEqual(comum.motivo(nome, notas, EXPS, escolhidos), texto, nome)


class EscolherOficial(unittest.TestCase):
    def test_maior_media_na_validacao(self):
        notas = {"base": [0.50, 0.52], "img1280": [0.60, 0.58], "final": [0.59, 0.60]}
        self.assertEqual(comum.escolher_oficial(notas), "final")   # 0,595 > 0,59 > 0,51


class F1(unittest.TestCase):
    def test_exemplo_da_aula(self):
        self.assertAlmostEqual(comum.f1(0.75, 0.60), 0.6667, places=4)   # 2 x 0,75 x 0,60 / 1,35

    def test_sem_acertos_e_zero(self):
        self.assertEqual(comum.f1(0.0, 0.0), 0.0)


class EpocaBest(unittest.TestCase):
    def test_ultima_epoca_com_o_maior_map50_95(self):
        # a YOLO regrava o best.pt quando a nota empata com a melhor, então vale a última época do empate
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "results.csv")
            with open(p, "w") as f:
                f.write("epoch,time,metrics/mAP50(B),metrics/mAP50-95(B)\n"
                        "1,10,0.5,0.1\n2,20,0.9,0.3\n3,30,0.6,0.3\n4,40,0.95,0.2\n")
            self.assertEqual(comum.epoca_best(p), (3, 4))   # (época do best.pt, épocas treinadas)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TreinoFalhou(unittest.TestCase):
    CAB = "epoch,time,metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss\n"

    def falhou(self, linhas):
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "results.csv")
            with open(p, "w") as f:
                f.write(self.CAB + linhas)
            return comum.treino_falhou(p), comum.instabilidade(p)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_treino_normal_nao_falhou(self):
        self.assertEqual(self.falhou("1,10,0.5,0.1,1.2\n2,20,0.9,0.3,1.0\n3,30,0.9,0.4,0.9\n"), (None, []))

    def test_best_na_primeira_epoca_e_falha(self):
        # o modelo_s_s1 e o so_reais_s1 da primeira busca: a nota só caiu depois da 1ª época
        motivo, _ = self.falhou("1,10,0.5,0.17,1.2\n2,20,0.1,0.05,3.0\n3,30,0.0,0.0,4.0\n")
        self.assertIn("nunca melhorou", motivo)

    def test_perda_nan_no_fim_e_falha(self):
        motivo, _ = self.falhou("1,10,0.5,0.1,1.2\n2,20,0.9,0.3,nan\n")
        self.assertIn("val/box_loss", motivo)

    def test_metrica_nan_e_falha(self):
        motivo, _ = self.falhou("1,10,0.5,0.1,1.2\n2,20,nan,0.3,1.0\n3,30,0.9,0.4,0.9\n")
        self.assertIn("metrics/mAP50(B)", motivo)

    def test_perda_nan_passageira_e_so_aviso(self):
        # o modelo_s_s0 e o s2: NaN em algumas épocas, mas o treino se recuperou e terminou bem
        self.assertEqual(self.falhou("1,10,0.5,0.1,1.2\n2,20,0.6,0.2,nan\n3,30,0.9,0.4,0.9\n"), (None, [2]))


class TamanhoDoCarro(unittest.TestCase):
    def test_lado_medido_com_a_foto_em_640(self):
        # foto 1280 x 720: tudo vale a metade em 640 px; caixa 30 x 30 -> lado 15, 40 x 40 -> 20, 64 x 64 -> 32
        self.assertEqual(comum.faixa_tamanho((0, 0, 30, 30), 1280, 720), "< 16 px")
        self.assertEqual(comum.faixa_tamanho((0, 0, 40, 40), 1280, 720), "16 a 32 px")
        self.assertEqual(comum.faixa_tamanho((0, 0, 64, 64), 1280, 720), ">= 32 px")

    def test_lado_e_a_raiz_da_area(self):
        # 10 x 40 em 640 px: lado 20, embora o maior lado da caixa seja 40
        self.assertEqual(comum.faixa_tamanho((0, 0, 10, 40), 640, 480), "16 a 32 px")

    def test_recall_por_faixa(self):
        r = comum.recall_por_tamanho([("< 16 px", True), ("< 16 px", False), (">= 32 px", True)])
        self.assertEqual(list(r), list(comum.FAIXAS_TAMANHO))
        self.assertEqual(r["< 16 px"], dict(carros=2, acertos=1, recall=0.5))
        self.assertEqual(r["16 a 32 px"], dict(carros=0, acertos=0, recall=None))
        self.assertEqual(r[">= 32 px"]["recall"], 1.0)


class EscolherBaseline(unittest.TestCase):
    def test_maior_nota_entre_as_que_nao_falharam(self):
        self.assertEqual(comum.escolher_baseline({0: (0.75, None), 1: (0.80, "nunca melhorou"), 2: (0.76, None)}), 2)

    def test_todas_falharam(self):
        self.assertIsNone(comum.escolher_baseline({0: (0.1, "NaN")}))


class ArquivoData(unittest.TestCase):
    def test_pasta_e_arquivo_conforme_o_experimento(self):
        j = os.path.join
        self.assertEqual(comum.arquivo_data(j("x", "dataset_det"), {"preproc": "nenhum", "dados": "todas"}),
                         j("x", "dataset_det", "data.yaml"))
        self.assertEqual(comum.arquivo_data(j("x", "dataset_det") + os.sep, {"preproc": "clahe", "dados": "reais"}),
                         j("x", "dataset_det_clahe", "data_reais.yaml"))


class ImpressaoDigital(unittest.TestCase):
    def test_muda_quando_um_rotulo_muda_e_ignora_os_pixels(self):
        tmp = tempfile.mkdtemp()
        try:
            for ds in ("dataset_det", "dataset_det_clahe"):
                for conj in ("train", "val"):
                    os.makedirs(os.path.join(tmp, ds, "labels", conj))
                    os.makedirs(os.path.join(tmp, ds, "images", conj))
                    with open(os.path.join(tmp, ds, "labels", conj, "a.txt"), "w") as f:
                        f.write("0 0.5 0.5 0.1 0.1\n")
                    with open(os.path.join(tmp, ds, "images", conj, "a.jpg"), "wb") as f:
                        f.write(ds.encode())   # pixels diferentes nas duas cópias
            ds = os.path.join(tmp, "dataset_det")
            antes = comum.impressao_digital(ds)
            self.assertEqual(antes, comum.impressao_digital(ds + "_clahe"))   # CLAHE muda pixels, não rótulos
            with open(os.path.join(ds, "labels", "val", "a.txt"), "w") as f:
                f.write("0 0.5 0.5 0.1 0.2\n")
            editado = comum.impressao_digital(ds)
            self.assertNotEqual(editado, antes)
            os.rename(os.path.join(ds, "labels", "val", "a.txt"), os.path.join(ds, "labels", "test_a.txt"))
            os.makedirs(os.path.join(ds, "labels", "test"))
            os.rename(os.path.join(ds, "labels", "test_a.txt"), os.path.join(ds, "labels", "test", "a.txt"))
            self.assertNotEqual(comum.impressao_digital(ds), editado)   # mesmo rótulo em outro conjunto também conta
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class CaminhosPadrao(unittest.TestCase):
    """Os scripts ficam em deteccao/scripts/, mas leem e gravam em dados/ e em deteccao/."""

    def test_raiz_do_repositorio(self):
        for nome in ("1_preparar_dataset", "2_treinar", "4_avaliar_teste"):
            self.assertEqual(importlib.import_module(nome).RAIZ, RAIZ, nome)

    def test_pesos_pre_treinados_ficam_em_deteccao(self):
        self.assertEqual(importlib.import_module("2_treinar").PESOS, os.path.join(DETECCAO, "pesos_pre_treinados"))


class CompletarPastas(unittest.TestCase):
    def test_padrao_absoluto_e_separado_no_teste_rapido(self):
        # caminho relativo em project= a YOLO poe dentro de runs/detect/; por isso as pastas saem absolutas
        import argparse
        a = argparse.Namespace(resultados=None, runs=None, teste_rapido=False)
        comum.completar_pastas(a)
        self.assertEqual(a.resultados, os.path.join(DETECCAO, "resultados"))
        self.assertEqual(a.runs, os.path.join(DETECCAO, "runs"))
        a = argparse.Namespace(resultados="meus_resultados", runs=None, teste_rapido=True)
        comum.completar_pastas(a)
        self.assertEqual(a.resultados, os.path.abspath("meus_resultados"))
        self.assertEqual(a.runs, os.path.join(DETECCAO, "runs_teste_rapido"))


class PrepararDataset(unittest.TestCase):
    """Roda o 1_preparar_dataset.py de verdade, sobre as anotações do repositório, numa pasta temporária."""

    @classmethod
    def setUpClass(cls):
        preparar_dataset = importlib.import_module("1_preparar_dataset")
        cls.tmp = tempfile.mkdtemp()
        cls.saida = os.path.join(cls.tmp, "dataset_det")
        preparar_dataset.main(["--saida", cls.saida])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def pasta(self, conj):
        return sorted(os.listdir(os.path.join(self.saida, "images", conj)))

    def todas(self):
        return [n for c in ("train", "val", "test") for n in self.pasta(c)]

    def test_os_tres_conjuntos_tem_imagens(self):
        for c in ("train", "val", "test"):
            self.assertTrue(self.pasta(c), c)

    def test_nenhum_dia_real_em_dois_conjuntos(self):
        dias = {}
        for c in ("train", "val", "test"):
            for n in self.pasta(c):
                if not comum.eh_sintetica(n):
                    d = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", n).groups()
                    dias.setdefault(d, set()).add(c)
        for d, conjs in dias.items():
            self.assertEqual(len(conjs), 1, d)

    def test_validacao_e_teste_so_tem_fotos_reais(self):
        for c in ("val", "test"):
            self.assertEqual([n for n in self.pasta(c) if comum.eh_sintetica(n)], [], c)

    def test_sintetica_so_entra_com_a_origem_no_treino(self):
        treino = {os.path.splitext(n)[0] for n in self.pasta("train")}
        reais = {n for n in treino if not comum.eh_sintetica(n)}
        for n in treino:
            m = re.match(r"(.+)_inpainting_(baixa|meio)(_v\d+)?$", n)
            if m:
                self.assertIn(m.group(1), reais, n)
        for r in csv.DictReader(open(os.path.join(RAIZ, "dados", "origem_ia.csv"), encoding="utf-8")):
            if os.path.splitext(r["imagem"])[0] in treino:
                self.assertIn(os.path.splitext(r["origem"])[0], reais, r["imagem"])

    def test_toda_foto_real_de_dados_anotacoes_entra_no_dataset(self):
        # sem lista de exclusão no script: foto com anotação incompleta sai de dados/anotacoes (vai para dados/anotar)
        pasta = os.path.join(RAIZ, "dados", "anotacoes", "imagens")
        reais = sorted(n for n in os.listdir(pasta) if not comum.eh_sintetica(n))
        self.assertEqual(sorted(n for n in self.todas() if not comum.eh_sintetica(n)), reais)

    def test_toda_imagem_tem_rotulo_so_com_a_classe_0(self):
        for c in ("train", "val", "test"):
            for n in self.pasta(c):
                p = os.path.join(self.saida, "labels", c, os.path.splitext(n)[0] + ".txt")
                linhas = [l for l in open(p).read().splitlines() if l.strip()]
                self.assertTrue(linhas, p)
                self.assertEqual({l.split()[0] for l in linhas}, {"0"}, p)

    def test_motos_nao_viram_carro(self):
        # 2026-09-15_08-28-34_2 tem 35 carros e 5 motos na anotação (32 originais + 3 da revisão de 07/12)
        nome = "2026-09-15_08-28-34_2.txt"
        achados = [os.path.join(self.saida, "labels", c, nome) for c in ("train", "val", "test")
                   if os.path.exists(os.path.join(self.saida, "labels", c, nome))]
        self.assertEqual(len(achados), 1)
        self.assertEqual(len([l for l in open(achados[0]).read().splitlines() if l.strip()]), 35)

    def test_treino_so_reais_e_o_treino_sem_sinteticas(self):
        self.assertEqual(self.pasta("train_reais"), [n for n in self.pasta("train") if not comum.eh_sintetica(n)])

    @unittest.skipUnless(TEM_YOLO, "precisa da ultralytics")
    def test_a_yolo_le_os_dois_data_yaml(self):
        from ultralytics.data.utils import check_det_dataset
        for arq, pasta in (("data.yaml", "train"), ("data_reais.yaml", "train_reais")):
            d = check_det_dataset(os.path.join(self.saida, arq))
            self.assertEqual(d["names"], {0: "carro"})
            self.assertEqual(os.path.normcase(os.path.abspath(d["train"])),
                             os.path.normcase(os.path.join(self.saida, "images", pasta)))


@unittest.skipUnless(TEM_CV2, "precisa do opencv")
class PrepararDatasetClahe(unittest.TestCase):
    def test_mesma_divisao_e_rotulos_com_imagens_realcadas(self):
        preparar_dataset = importlib.import_module("1_preparar_dataset")
        from PIL import Image, ImageChops
        tmp = tempfile.mkdtemp()
        try:
            saida = os.path.join(tmp, "dataset_det")
            preparar_dataset.main(["--saida", saida, "--clahe"])
            for c in ("train", "val", "test", "train_reais"):
                self.assertEqual(sorted(os.listdir(os.path.join(saida, "images", c))),
                                 sorted(os.listdir(os.path.join(saida + "_clahe", "images", c))), c)
                for n in os.listdir(os.path.join(saida, "labels", c)):
                    self.assertEqual(open(os.path.join(saida, "labels", c, n)).read(),
                                     open(os.path.join(saida + "_clahe", "labels", c, n)).read(), n)
            n = sorted(os.listdir(os.path.join(saida, "images", "val")))[0]
            a = Image.open(os.path.join(saida, "images", "val", n)).convert("RGB")
            b = Image.open(os.path.join(saida + "_clahe", "images", "val", n)).convert("RGB")
            self.assertEqual(a.size, b.size)
            self.assertIsNotNone(ImageChops.difference(a, b).getbbox())   # os pixels mudaram
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(TEM_YOLO, "precisa da ultralytics")
class PipelineCompleto(unittest.TestCase):
    """1_preparar_dataset -> 2_treinar (1 época, --teste-rapido) -> 3_resumir_busca -> 4_avaliar_teste, numa pasta temporária.
    Leva alguns minutos na CPU; serve para conferir a máquina do treino antes da busca de verdade."""

    def test_treina_resume_e_avalia(self):
        tmp = tempfile.mkdtemp()
        try:
            ds, res, runs = (os.path.join(tmp, n) for n in ("dataset_det", "resultados", "runs"))

            def rodar(script, *args):
                r = subprocess.run([sys.executable, os.path.join(AQUI, script), *args], cwd=tmp,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
                self.assertEqual(r.returncode, 0, f"{script} falhou:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")

            pastas = ["--dados", ds, "--resultados", res, "--runs", runs]
            rodar("1_preparar_dataset.py", "--saida", ds)
            rodar("2_treinar.py", "--exp", "base", "so_reais", "--seeds", "0", "--teste-rapido", *pastas)
            for nome in ("base_s0", "so_reais_s0"):
                m = json.load(open(os.path.join(res, "busca", nome, "metricas_val.json")))
                for k in ("P", "R", "F1", "mAP50", "mAP50_95"):
                    self.assertTrue(0.0 <= m[k] <= 1.0, (nome, k, m[k]))
                self.assertTrue(os.path.exists(os.path.join(res, "busca", nome, "results.csv")))

            # rodar de novo não treina de novo: uma busca interrompida continua de onde parou
            arq = os.path.join(res, "busca", "base_s0", "metricas_val.json")
            antes = os.path.getmtime(arq)
            rodar("2_treinar.py", "--exp", "base", "--seeds", "0", "--teste-rapido", *pastas)
            self.assertEqual(os.path.getmtime(arq), antes)

            # mas se o dataset mudou (ex.: anotação corrigida no meio da busca), não reaproveita o treino antigo
            rotulo = sorted(glob.glob(os.path.join(ds, "labels", "val", "*.txt")))[0]
            original = open(rotulo).read()
            with open(rotulo, "a") as f:
                f.write("0 0.5 0.5 0.01 0.01\n")
            r = subprocess.run([sys.executable, os.path.join(AQUI, "2_treinar.py"), "--exp", "base", "--seeds", "0",
                                "--teste-rapido", *pastas], cwd=tmp, capture_output=True, text=True, encoding="utf-8",
                               errors="replace")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("o dataset mudou", r.stdout + r.stderr)
            with open(rotulo, "w") as f:
                f.write(original)

            rodar("3_resumir_busca.py", "--resultados", res)
            self.assertIn(json.load(open(os.path.join(res, "oficial.json")))["exp"], ("base", "so_reais"))

            rodar("4_avaliar_teste.py", *pastas)
            resumo = json.load(open(os.path.join(res, "teste", "resumo.json")))
            for peso in ("best", "last"):
                self.assertTrue(0.0 <= resumo["pesos"][peso]["mAP50_95"] <= 1.0)
                self.assertEqual(resumo["pesos"][peso]["epoca"], 1)               # teste rápido: 1 época
                self.assertIn("mAP50_95_val", resumo["pesos"][peso])
            # referência simples para a contagem: chutar sempre a média de carros por foto do treino
            n_treino = [len([l for l in open(p).read().splitlines() if l.strip()])
                        for p in glob.glob(os.path.join(ds, "labels", "train_reais", "*.txt"))]
            self.assertEqual(resumo["contagem"]["referencia_carros_por_foto"], round(sum(n_treino) / len(n_treino), 1))
            self.assertTrue(os.path.exists(os.path.join(res, "teste", "erros_alta_confianca.csv")))
            imagens_teste = sorted(os.listdir(os.path.join(ds, "images", "test")))
            linhas = list(csv.DictReader(open(os.path.join(res, "teste", "previsoes_teste.csv"), encoding="utf-8")))
            self.assertEqual(sorted(r["imagem"] for r in linhas), imagens_teste)
            for r in linhas:
                rotulo = os.path.join(ds, "labels", "test", os.path.splitext(r["imagem"])[0] + ".txt")
                n_real = len([l for l in open(rotulo).read().splitlines() if l.strip()])
                self.assertEqual(int(r["carros_reais"]), n_real, r["imagem"])
                self.assertEqual(int(r["acertos"]) + int(r["perdidos"]), n_real, r["imagem"])
                self.assertEqual(int(r["acertos"]) + int(r["falsos_positivos"]), int(r["carros_previstos"]), r["imagem"])
                self.assertTrue(os.path.exists(os.path.join(res, "teste", "galeria", os.path.splitext(r["imagem"])[0] + ".jpg")))
            self.assertTrue(os.path.exists(os.path.join(res, "modelo_final", "best.pt")))
            self.assertEqual(list(resumo["recall_por_tamanho"]), list(comum.FAIXAS_TAMANHO))
            self.assertEqual(sum(v["carros"] for v in resumo["recall_por_tamanho"].values()),
                             sum(int(r["carros_reais"]) for r in linhas))
            self.assertIn("Recall por tamanho", open(os.path.join(res, "teste", "teste.md"), encoding="utf-8").read())

            # baseline no teste: se o oficial for a própria base, aponta o oficial para o so_reais para o baseline
            # ser avaliado à parte, como na busca de verdade
            if resumo["baseline"]["igual_ao_oficial"]:
                arq = os.path.join(res, "oficial.json")
                of = json.load(open(arq))
                m = json.load(open(os.path.join(res, "busca", "so_reais_s0", "metricas_val.json")))
                of.update(exp="so_reais", seed=0, pasta="so_reais_s0", mAP50_95_val=m["mAP50_95"])
                json.dump(of, open(arq, "w"))
                rodar("4_avaliar_teste.py", *pastas)
                resumo = json.load(open(os.path.join(res, "teste", "resumo.json")))
            b = resumo["baseline"]
            self.assertFalse(b["igual_ao_oficial"])
            self.assertEqual((b["exp"], b["seed"]), ("base", 0))
            self.assertTrue(0.0 <= b["teste"]["mAP50_95"] <= 1.0)
            self.assertTrue(os.path.exists(os.path.join(res, "teste", "baseline", "previsoes_teste.csv")))
            self.assertTrue(glob.glob(os.path.join(res, "teste", "baseline", "graficos_best", "*.png")))
            self.assertIn("Baseline (base)", open(os.path.join(res, "teste", "teste.md"), encoding="utf-8").read())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
