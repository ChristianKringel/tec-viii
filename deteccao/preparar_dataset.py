import os, sys, csv, glob, shutil, argparse
from collections import Counter, defaultdict
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, AQUI)
from comum import (CLASSE, CONJUNTOS, dia_da_foto, origem_inpainting, escolher_divisao, limpar_rotulos,  # noqa: E402
                   saida_utf8)

# Monta o dataset de detecção no formato da YOLO: images/ e labels/ com train, val e test, e o data.yaml.
# - Uma classe só, "carro". As 17 motos ficam de fora: as 10 reais são todas da sequência das 08:28 de 15/09,
#   então não há como treinar e avaliar essa classe. Caixas duplicadas ou minúsculas também saem (comum.py).
# - Fotos reais divididas por DIA. Na detecção a unidade é o carro: o mesmo carro na mesma vaga, fotografado
#   minutos depois, é o mesmo objeto, e a regra dos 20 s da classificação deixaria ele no treino e no teste.
#   O script testa todas as atribuições de dias e fica com a mais perto de 50/20/30 (padrão da disciplina)
#   contando caixas, e não imagens, porque as métricas da detecção são calculadas por caixa.
# - val/ e test/ só com fotos reais. Sintéticas só no treino, e só se a foto de origem também estiver no treino
#   (inpainting: origem no nome; IA: dados/extras/origem_ia.csv). As de IA sem origem conhecida (nenhuma foto real com
#   250+ pontos SIFT em comum, ver classificacao/experimentos/origem_ia.py) entram no treino, como na classificação.
# - Fotos com anotação errada ficam de fora (EXCLUIDAS). Anotou no CVAT? Tire daqui.
# - images/train_reais + data_reais.yaml: o mesmo treino sem as sintéticas (experimento "so_reais").
# - --clahe: cria também <saida>_clahe, com a mesma divisão e CLAHE no canal L (clipLimit 2, blocos 8x8, como na
#   aula de pré-processamento) em todas as imagens: pré-processamento vale para treino, validação e teste.
# Uso: python deteccao/preparar_dataset.py [--saida deteccao/dataset_det] [--clahe]
EXCLUIDAS = {
    "WhatsApp Image 2026-09-15 at 08.04.24": "rótulo vazio: pátio cheio sem nenhuma caixa (já tinha sido "
                                             "descartada como repetida na entrega do dataset)",
    "WhatsApp Image 2026-09-15 at 08.33.12": "anotação incompleta: ~10 carros sem caixa (ver rotulos_corrigidos.csv)",
}
ALVO = (0.5, 0.2, 0.3)
YAML = """# Dataset de deteccao gerado por deteccao/preparar_dataset.py (nao editar a mao).
# Sem a linha path: a YOLO usa a pasta deste arquivo como raiz, entao funciona em qualquer maquina.
train: images/{train}
val: images/val
test: images/test
names:
  0: {classe}
"""


def aplicar_clahe(origem, destino):
    import cv2
    import numpy as np
    im = cv2.imdecode(np.fromfile(origem, np.uint8), cv2.IMREAD_COLOR)   # imdecode/tofile aceitam qualquer caminho
    l, a, b = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    ok, buf = cv2.imencode(os.path.splitext(destino)[1], cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR))
    buf.tofile(destino)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Monta o dataset de detecção (YOLO) a partir de dados/anotacoes/.")
    ap.add_argument("--anotacoes", default=os.path.join(RAIZ, "dados", "anotacoes"))
    ap.add_argument("--saida", default=os.path.join(RAIZ, "deteccao", "dataset_det"))
    ap.add_argument("--clahe", action="store_true", help="cria também <saida>_clahe")
    a = ap.parse_args(argv)
    saida_utf8()

    nomes = open(os.path.join(a.anotacoes, "obj.names"), encoding="utf-8").read().split()
    imagens = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(a.anotacoes, "imagens", "*"))
               if p.lower().endswith((".jpg", ".jpeg", ".png"))}
    origem_ia = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(RAIZ, "dados", "extras", "origem_ia.csv"), encoding="utf-8")):
        origem_ia[os.path.splitext(r["imagem"])[0]].append(os.path.splitext(r["origem"])[0])

    # Rótulos limpos
    rotulos, descartes = {}, Counter()
    for stem, p in sorted(imagens.items()):
        W, H = Image.open(p).size
        rotulos[stem], desc = limpar_rotulos(open(os.path.join(a.anotacoes, stem + ".txt")).read().splitlines(),
                                             nomes, W, H)
        for motivo, linha in desc:
            descartes[motivo] += 1
            if not motivo.startswith("classe"):
                print(f"AVISO: {motivo} em {stem}: {linha}")

    # Divisão das fotos reais por dia; sintéticas seguem a origem
    reais = sorted(s for s in imagens if not s.startswith("gerada_") and s not in EXCLUIDAS)
    caixas_dia = Counter()
    for s in reais:
        caixas_dia[dia_da_foto(s)] += len(rotulos[s])
    divisao = escolher_divisao(caixas_dia, ALVO)
    destino = {s: divisao[dia_da_foto(s)] for s in reais}
    linhas = [(s, "real", dia_da_foto(s), "", "excluida", len(rotulos[s]), EXCLUIDAS[s]) for s in sorted(EXCLUIDAS)
              if s in imagens]
    linhas += [(s, "real", dia_da_foto(s), "", destino[s], len(rotulos[s]), "") for s in reais]
    for s in sorted(imagens):
        if not s.startswith("gerada_"):
            continue
        o = origem_inpainting(s)
        origens = [o] if o else origem_ia.get(s, [])
        fora = [x for x in origens if destino.get(x) != "train"]
        tipo = "inpainting" if o else "ia"
        if fora:
            linhas.append((s, tipo, "", "; ".join(origens), "descartada", len(rotulos[s]),
                           "origem fora do treino: " + "; ".join(fora)))
        else:
            destino[s] = "train"
            linhas.append((s, tipo, "", "; ".join(origens), "train", len(rotulos[s]),
                           "" if origens else "origem desconhecida"))

    # Cópia no formato da YOLO (os originais ficam intactos)
    shutil.rmtree(a.saida, ignore_errors=True)
    for c in CONJUNTOS + ("train_reais",):
        os.makedirs(os.path.join(a.saida, "images", c))
        os.makedirs(os.path.join(a.saida, "labels", c))
    for s, c in destino.items():
        for conj in (c, "train_reais") if (c == "train" and not s.startswith("gerada_")) else (c,):
            shutil.copy2(imagens[s], os.path.join(a.saida, "images", conj, os.path.basename(imagens[s])))
            with open(os.path.join(a.saida, "labels", conj, s + ".txt"), "w") as f:
                f.write("\n".join(rotulos[s]) + "\n")
    for arq, pasta in (("data.yaml", "train"), ("data_reais.yaml", "train_reais")):
        with open(os.path.join(a.saida, arq), "w", encoding="utf-8") as f:
            f.write(YAML.format(train=pasta, classe=CLASSE))
    with open(os.path.join(a.saida, "split.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagem", "tipo", "dia", "origem", "conjunto", "caixas", "obs"])
        w.writerows(sorted(linhas, key=lambda r: (r[4], r[1], r[0])))

    # Conferência (o manual de divisão pede a tabela no fim)
    for s, c in destino.items():
        if s.startswith("gerada_"):
            assert c == "train", s
    dias_por_conj = defaultdict(set)
    for s in reais:
        dias_por_conj[destino[s]].add(dia_da_foto(s))
    assert not (dias_por_conj["train"] & dias_por_conj["val"] or dias_por_conj["train"] & dias_por_conj["test"]
                or dias_por_conj["val"] & dias_por_conj["test"]), "um dia caiu em dois conjuntos"
    total = sum(len(rotulos[s]) for s in reais)
    print(f"\n{len(reais)} fotos reais de {len(caixas_dia)} dias, {total} carros; "
          f"excluídas: {len(EXCLUIDAS)}; caixas descartadas: {dict(descartes)}")
    print(f"\n{'dia':12s}{'conjunto':>10s}{'fotos':>7s}{'carros':>8s}")
    for d in sorted(caixas_dia):
        print(f"{d:12s}{divisao[d]:>10s}{sum(dia_da_foto(s) == d for s in reais):7d}{caixas_dia[d]:8d}")
    print(f"\n{'conjunto':10s}{'reais':>7s}{'sintéticas':>12s}{'carros (reais)':>16s}{'%':>7s}{'carros (todas)':>16s}")
    for c in CONJUNTOS:
        r = [s for s in reais if destino[s] == c]
        si = [s for s, d in destino.items() if d == c and s.startswith("gerada_")]
        cr = sum(len(rotulos[s]) for s in r)
        print(f"{c:10s}{len(r):7d}{len(si):12d}{cr:16d}{cr / total:7.1%}{cr + sum(len(rotulos[s]) for s in si):16d}")
    print(f"descartadas (origem em val/teste): {sum(r[4] == 'descartada' for r in linhas)}")

    if a.clahe:
        dst = a.saida.rstrip("/\\") + "_clahe"
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(a.saida, dst, ignore=shutil.ignore_patterns("*.jpg", "*.jpeg", "*.png", "*.cache"))
        for p in glob.glob(os.path.join(a.saida, "images", "*", "*")):
            aplicar_clahe(p, os.path.join(dst, os.path.relpath(p, a.saida)))
        print(f"\ncópia com CLAHE em {dst}")
    print(f"\ndataset em {a.saida}")


if __name__ == "__main__":
    main()
