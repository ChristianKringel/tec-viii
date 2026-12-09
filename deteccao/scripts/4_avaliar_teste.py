import os, sys, csv, json, glob, shutil, argparse, statistics

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))   # o script fica em deteccao/scripts/
sys.path.insert(0, AQUI)
from comum import (casar, escolher_conf, classe_ocupacao, xyxy, f1, epoca_best, arquivo_data,  # noqa: E402
                   completar_pastas, saida_utf8, faixa_tamanho, recall_por_tamanho, escolher_baseline,
                   treino_falhou)

# Avalia o modelo oficial (<resultados>/oficial.json, do 3_resumir_busca.py) no TESTE, uma vez, depois de toda a busca.
# Grava em <resultados>/teste/:
# - resumo.json e teste.md: P, R, F1, mAP50 e mAP50-95 no teste do best.pt e do last.pt (model.val com
#   split="test"), com a época e o mAP50-95 de validação de cada um; graficos_best/ e graficos_last/: matriz de
#   confusão e curvas da YOLO.
# - Contagem de carros, o objetivo do projeto: o limiar de confiança que melhor acerta a contagem é escolhido na
#   VALIDAÇÃO e só depois aplicado ao teste. previsoes_teste.csv, por imagem: carros reais e previstos, acertos
#   (IoU >= 0,5 com uma caixa real), falsos positivos, perdidos e a classe de ocupação que sairia da contagem
#   (mesmos limites da classificação). Referência simples para comparar: chutar sempre a média de carros por foto
#   do treino.
# - galeria/: cada imagem do teste com os acertos em azul, os falsos positivos em vermelho e os carros perdidos em
#   amarelo. erros/: recortes dos falsos positivos mais confiantes (erros_alta_confianca.csv) e dos maiores carros
#   perdidos (perdidos.csv), para a análise dos erros.
# - Baseline: o mesmo teste para a base da busca (yolo26n, 640 px), na semente de maior nota na validação (a mesma
#   regra do oficial), para comparar o modelo proposto com o de partida. Só mostra: nenhuma escolha usa o teste.
#   Fica em teste/baseline/ (gráficos e previsoes_teste.csv) e na tabela de comparação do teste.md.
# - Recall por tamanho do carro (< 16, 16 a 32 e >= 32 px de lado, com a foto reduzida a 640 px), no limiar de
#   contagem de cada modelo: mostra onde cada um perde carros.
# E copia o best.pt oficial para <resultados>/modelo_final/, com o limiar de contagem em info.json.
# Uso: python deteccao/scripts/4_avaliar_teste.py [--dados deteccao/dataset_det] [--resultados ...] [--runs ...] [--device 0]
LIMIARES = [round(0.05 * i, 2) for i in range(1, 19)]   # 0,05 a 0,90
CONF_MIN = 0.01                                        # previsões abaixo disso nem entram na busca do limiar
IOU_ACERTO = 0.5
N_ERROS = 12                                           # recortes de cada tipo de erro
AZUL, VERMELHO, AMARELO = (37, 125, 224), (236, 70, 71), (242, 166, 0)   # claros e escuros diferentes: legível
LARGURA_GALERIA = 1600                                                  # também para daltônicos


def br(x, casas=3):
    return f"{x:.{casas}f}".replace(".", ",")


def metricas(m):
    p, r = float(m.box.mp), float(m.box.mr)
    return dict(P=p, R=r, F1=f1(p, r), mAP50=float(m.box.map50), mAP50_95=float(m.box.map))


def nota_val_por_epoca(arq_results_csv):
    with open(arq_results_csv, encoding="utf-8") as f:
        linhas = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    return {int(float(r["epoch"])): float(r["metrics/mAP50-95(B)"]) for r in linhas}


def prever(modelo, pasta, imgsz, extra):
    """{nome da imagem: (W, H, [(caixa xyxy em pixels, confiança)])}"""
    imagens = sorted(glob.glob(os.path.join(pasta, "*")))
    out = {}
    for r in modelo.predict(source=imagens, imgsz=imgsz, conf=CONF_MIN, stream=True, verbose=False, **extra):
        h, w = r.orig_shape
        caixas = [tuple(c) for c in r.boxes.xyxy.cpu().numpy().tolist()]
        out[os.path.basename(r.path)] = (w, h, list(zip(caixas, r.boxes.conf.cpu().numpy().tolist())))
    return out


def caixas_reais(pasta_rotulos, nome, W, H):
    linhas = open(os.path.join(pasta_rotulos, os.path.splitext(nome)[0] + ".txt")).read().splitlines()
    return [xyxy(*map(float, l.split()[1:]), W, H) for l in linhas if l.strip()]


def avaliar_imagens(pt, pasta_exp, conf):
    """Para cada foto do teste: (nome, W, H, caixas reais, previsões acima do limiar, pares, fp, fn)."""
    for nome in sorted(pt):
        w, h, prev = pt[nome]
        gt = caixas_reais(os.path.join(pasta_exp, "labels", "test"), nome, w, h)
        sel = [p for p in prev if p[1] >= conf]
        pares, fp, fn = casar(gt, sel, IOU_ACERTO)
        yield nome, w, h, gt, sel, pares, fp, fn


def linha_contagem(nome, gt, sel, pares, fp, fn):
    return dict(imagem=nome, carros_reais=len(gt), carros_previstos=len(sel), acertos=len(pares),
                falsos_positivos=len(fp), perdidos=len(fn), erro_contagem=len(sel) - len(gt),
                ocupacao_real=classe_ocupacao(len(gt)), ocupacao_prevista=classe_ocupacao(len(sel)))


def tamanhos(gt, pares, w, h):
    """[(faixa de tamanho, acertou)] de cada carro anotado da foto."""
    acertados = {j for _, j in pares}
    return [(faixa_tamanho(c, w, h), j in acertados) for j, c in enumerate(gt)]


def limiar_na_validacao(modelo, pasta_exp, imgsz, extra):
    """O limiar de confiança que melhor acerta a contagem na VALIDAÇÃO: (limiar, erro absoluto médio)."""
    pv = prever(modelo, os.path.join(pasta_exp, "images", "val"), imgsz, extra)
    contagens = [(len(caixas_reais(os.path.join(pasta_exp, "labels", "val"), n, w, h)), [c for _, c in prev])
                 for n, (w, h, prev) in pv.items()]
    return escolher_conf(contagens, LIMIARES)


def val_teste(peso, data, imgsz, batch, projeto, nome, graficos, extra, workers):
    """model.val no teste; copia os gráficos da YOLO para a pasta graficos. Devolve P, R, F1, mAP50 e mAP50-95."""
    from ultralytics import YOLO
    m = YOLO(peso).val(data=data, split="test", imgsz=imgsz, batch=batch, project=projeto, name=nome,
                       exist_ok=True, plots=True, verbose=False,
                       **extra, **({"workers": workers} if workers is not None else {}))
    os.makedirs(graficos, exist_ok=True)
    for arq in glob.glob(os.path.join(projeto, nome, "*")):
        if arq.lower().endswith((".png", ".jpg")):
            shutil.copy2(arq, graficos)
    return metricas(m)


def gravar_csv(arq, linhas):
    with open(arq, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def descricao(treino, dados):
    d = f"{treino['model'][:-3]}, {treino['imgsz']} px"
    return d + (", CLAHE" if dados.get("preproc") == "clahe" else "") + (
        ", só fotos reais" if dados.get("dados") == "reais" else "")


def avaliar_baseline(a, oficial, extra, saida):
    """A base da busca no teste, para a comparação com o oficial. None se não houver baseline separado para avaliar."""
    from ultralytics import YOLO
    sementes = {}
    for arq in glob.glob(os.path.join(a.resultados, "busca", "base_s*", "metricas_val.json")):
        r = json.load(open(arq, encoding="utf-8"))
        res = os.path.join(os.path.dirname(arq), "results.csv")
        sementes[r["seed"]] = (r["mAP50_95"], treino_falhou(res) if os.path.exists(res) else r.get("falhou"))
    seed = escolher_baseline(sementes)
    if seed is None:
        print("AVISO: nenhum treino da base válido em busca/: o teste fica sem o baseline")
        return None
    if oficial["exp"] == "base" and oficial["seed"] == seed:
        return dict(igual_ao_oficial=True, exp="base", seed=seed)
    pasta = f"base_s{seed}"
    met = json.load(open(os.path.join(a.resultados, "busca", pasta, "metricas_val.json"), encoding="utf-8"))
    pasta_run = os.path.join(a.runs, pasta)
    peso = os.path.join(pasta_run, "weights", "best.pt")
    if not os.path.exists(peso):
        print(f"AVISO: falta {peso}: o teste fica sem o baseline")
        return None
    imgsz, batch = met["treino"]["imgsz"], met["treino"]["batch"]
    data = arquivo_data(a.dados, {**met["dados"], "dados": "todas"})
    pasta_exp = os.path.dirname(data)
    destino = os.path.join(saida, "baseline")
    teste = val_teste(peso, data, imgsz, batch, pasta_run, "teste_best", os.path.join(destino, "graficos_best"),
                      extra, a.workers)
    modelo = YOLO(peso)
    conf, mae_val = limiar_na_validacao(modelo, pasta_exp, imgsz, extra)
    linhas, carros = [], []
    for nome, w, h, gt, sel, pares, fp, fn in avaliar_imagens(prever(modelo, os.path.join(pasta_exp, "images", "test"),
                                                                     imgsz, extra), pasta_exp, conf):
        linhas.append(linha_contagem(nome, gt, sel, pares, fp, fn))
        carros += tamanhos(gt, pares, w, h)
    gravar_csv(os.path.join(destino, "previsoes_teste.csv"), linhas)
    ep_best, epocas = epoca_best(os.path.join(pasta_run, "results.csv"))
    return dict(igual_ao_oficial=False, exp="base", seed=seed, pasta=pasta, treino=met["treino"], dados=met["dados"],
                mAP50_95_val=met["mAP50_95"], epoca_best=ep_best, epocas=epocas, teste=teste, conf=conf,
                mae_val=mae_val, mae_teste=statistics.mean(abs(l["erro_contagem"]) for l in linhas),
                erro_medio_teste=statistics.mean(l["erro_contagem"] for l in linhas),
                recall_por_tamanho=recall_por_tamanho(carros))


def ordenada(c):
    """Modelo pouco treinado às vezes prevê caixa invertida (y2 < y1); o PIL só desenha caixa ordenada."""
    x1, x2, y1, y2 = sorted((c[0], c[2])) + sorted((c[1], c[3]))
    return x1, y1, x2, y2


def fonte(tamanho):
    from PIL import ImageFont
    for nome in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=tamanho)
    except TypeError:   # Pillow antigo
        return ImageFont.load_default()


def desenhar(origem, destino, gt, sel, pares, fp, fn, conf):
    from PIL import Image, ImageDraw
    im = Image.open(origem).convert("RGB")
    k = min(1.0, LARGURA_GALERIA / im.width)
    im = im.resize((round(im.width * k), round(im.height * k)))
    faixa = max(28, im.width // 40)
    tela = Image.new("RGB", (im.width, im.height + faixa), "white")
    tela.paste(im, (0, faixa))
    d = ImageDraw.Draw(tela)
    esp = max(2, im.width // 600)
    caixa = lambda c: [v * k + (faixa if i % 2 else 0) for i, v in enumerate(ordenada(c))]   # noqa: E731
    for j in fn:
        d.rectangle(caixa(gt[j]), outline=AMARELO, width=esp)
    for i in fp:
        d.rectangle(caixa(sel[i][0]), outline=VERMELHO, width=esp)
    for i, _ in pares:
        d.rectangle(caixa(sel[i][0]), outline=AZUL, width=esp)
    texto = (f"reais {len(gt)} · previstos {len(sel)} (conf ≥ {br(conf, 2)}) · azul: {len(pares)} acertos · "
             f"vermelho: {len(fp)} falsos positivos · amarelo: {len(fn)} perdidos")
    d.text((8, faixa * 0.2), texto, fill=(25, 25, 25), font=fonte(int(faixa * 0.55)))
    tela.save(destino, quality=85)


def recortar(origem, destino, c, cor):
    """O carro (ou o falso positivo) com o entorno, para ver por que o modelo errou."""
    from PIL import Image, ImageDraw
    im = Image.open(origem).convert("RGB")
    x1, y1, x2, y2 = ordenada(c)
    m = max(x2 - x1, y2 - y1, 48)
    r = (max(0, int(x1 - m)), max(0, int(y1 - m)), min(im.width, int(x2 + m)), min(im.height, int(y2 + m)))
    rec = im.crop(r)
    ImageDraw.Draw(rec).rectangle([x1 - r[0], y1 - r[1], x2 - r[0], y2 - r[1]], outline=cor,
                                  width=max(2, min(rec.size) // 100))
    k = 240 / rec.height
    rec.resize((max(1, round(rec.width * k)), 240)).save(destino, quality=90)


def comparacao_md(oficial, met, best, c, por_tamanho, baseline):
    """Tabelas do teste.md: baseline x proposto e recall por tamanho do carro."""
    pct = lambda v: "—" if v["recall"] is None else br(v["recall"])   # noqa: E731
    cab = ("| Modelo | Configuração | Semente | mAP50-95 val | P teste | R teste | F1 teste | mAP50 teste "
           "| mAP50-95 teste | Erro de contagem (carros/foto) |")
    prop = (f"| Proposto ({oficial['exp']}) | {descricao(met['treino'], met['dados'])} | {oficial['seed']} | "
            f"{br(oficial['mAP50_95_val'])} | " + " | ".join(br(best[k]) for k in ("P", "R", "F1", "mAP50", "mAP50_95"))
            + f" | {br(c['mae_teste'], 1)} |")
    if not baseline:
        return ["", "Baseline: não avaliado (ver o aviso na saída do script)."]
    if baseline["igual_ao_oficial"]:
        md = ["", "Baseline x proposto: nenhuma mudança superou a base, então o modelo proposto é a própria base.",
              "", cab, "|" + "---|" * 10, prop]
        tam = ["| Tamanho do carro | Carros | Recall |", "|---|---|---|"]
        tam += [f"| {f} | {v['carros']} | {pct(v)} |" for f, v in por_tamanho.items()]
    else:
        b, t = baseline, baseline["teste"]
        md = ["", "Baseline (a base da busca) x proposto (o modelo oficial), no mesmo teste. O teste não participou de "
              "nenhuma escolha: o baseline só é avaliado para a comparação.", "", cab, "|" + "---|" * 10,
              f"| Baseline (base) | {descricao(b['treino'], b['dados'])} | {b['seed']} | {br(b['mAP50_95_val'])} | "
              + " | ".join(br(t[k]) for k in ("P", "R", "F1", "mAP50", "mAP50_95")) + f" | {br(b['mae_teste'], 1)} |",
              prop]
        bt = b["recall_por_tamanho"]
        tam = ["| Tamanho do carro | Carros | Recall baseline | Recall proposto |", "|---|---|---|---|"]
        tam += [f"| {f} | {v['carros']} | {pct(bt[f])} | {pct(v)} |" for f, v in por_tamanho.items()]
    return md + ["", "Recall por tamanho do carro (lado = raiz da área, com a foto reduzida a 640 px no lado maior), "
                 "no limiar de contagem de cada modelo:", ""] + tam


def main(argv=None):
    ap = argparse.ArgumentParser(description="Avalia o modelo oficial no teste (uma vez, no fim).")
    ap.add_argument("--dados", default=os.path.join(RAIZ, "deteccao", "dataset_det"), help="saída do 1_preparar_dataset.py")
    ap.add_argument("--resultados", help="padrão: deteccao/resultados")
    ap.add_argument("--runs", help="padrão: deteccao/runs")
    ap.add_argument("--device", help="ex.: 0 (primeira GPU) ou cpu; padrão: a YOLO escolhe")
    ap.add_argument("--workers", type=int, help="processos que carregam as imagens (padrão da YOLO: 8)")
    ap.add_argument("--teste-rapido", action="store_true", help="usa as pastas do 2_treinar.py --teste-rapido")
    a = ap.parse_args(argv)
    completar_pastas(a)
    saida_utf8()
    a.dados = os.path.abspath(a.dados)
    from ultralytics import YOLO

    arq_oficial = os.path.join(a.resultados, "oficial.json")
    if not os.path.exists(arq_oficial):
        sys.exit(f"falta {arq_oficial}: rode antes python deteccao/scripts/3_resumir_busca.py")
    oficial = json.load(open(arq_oficial, encoding="utf-8"))
    met = json.load(open(os.path.join(a.resultados, "busca", oficial["pasta"], "metricas_val.json"), encoding="utf-8"))
    pasta_run = os.path.join(a.runs, oficial["pasta"])
    pesos = {p: os.path.join(pasta_run, "weights", p + ".pt") for p in ("best", "last")}
    for p in pesos.values():
        if not os.path.exists(p):
            sys.exit(f"falta {p}: rode na máquina do treino (os pesos ficam em {a.runs}, fora do git)")
    imgsz, batch = met["treino"]["imgsz"], met["treino"]["batch"]
    data = arquivo_data(a.dados, {**met["dados"], "dados": "todas"})   # val e teste são os mesmos nos dois yaml
    pasta_exp = os.path.dirname(data)   # dataset_det ou dataset_det_clahe: o modelo vê o que viu no treino
    extra = {"device": a.device} if a.device is not None else {}
    saida = os.path.join(a.resultados, "teste")
    shutil.rmtree(saida, ignore_errors=True)
    os.makedirs(os.path.join(saida, "galeria"))
    os.makedirs(os.path.join(saida, "erros"))

    # 1) Métricas de detecção no teste, best.pt x last.pt (a nota de validação de cada um vem do results.csv)
    ep_best, epocas = epoca_best(os.path.join(pasta_run, "results.csv"))
    nota_val = nota_val_por_epoca(os.path.join(pasta_run, "results.csv"))
    resultado = {}
    for nome, p in pesos.items():
        ep = ep_best if nome == "best" else epocas
        resultado[nome] = dict(epoca=ep, mAP50_95_val=nota_val[ep],
                               **val_teste(p, data, imgsz, batch, pasta_run, f"teste_{nome}",
                                           os.path.join(saida, f"graficos_{nome}"), extra, a.workers))

    # 2) Contagem: limiar escolhido na validação, aplicado ao teste
    modelo = YOLO(pesos["best"])
    conf, mae_val = limiar_na_validacao(modelo, pasta_exp, imgsz, extra)
    pt = prever(modelo, os.path.join(pasta_exp, "images", "test"), imgsz, extra)
    linhas, erros_fp, erros_fn, carros = [], [], [], []
    for nome, w, h, gt, sel, pares, fp, fn in avaliar_imagens(pt, pasta_exp, conf):
        linhas.append(linha_contagem(nome, gt, sel, pares, fp, fn))
        carros += tamanhos(gt, pares, w, h)
        erros_fp += [(sel[i][1], nome, sel[i][0]) for i in fp]
        erros_fn += [((gt[j][2] - gt[j][0]) * (gt[j][3] - gt[j][1]), nome, gt[j]) for j in fn]
        desenhar(os.path.join(a.dados, "images", "test", nome),   # desenha sobre a foto original, mesmo com CLAHE
                 os.path.join(saida, "galeria", os.path.splitext(nome)[0] + ".jpg"), gt, sel, pares, fp, fn, conf)
    gravar_csv(os.path.join(saida, "previsoes_teste.csv"), linhas)

    # Recortes dos erros: falsos positivos mais confiantes e os maiores carros perdidos
    tabelas = {}
    for tipo, erros, cor, campo in (("fp", erros_fp, VERMELHO, "confianca"), ("perdido", erros_fn, AMARELO, "area_px")):
        tabelas[tipo] = []
        for k, (valor, nome, c) in enumerate(sorted(erros, key=lambda e: -e[0])[:N_ERROS], 1):
            arq = f"{tipo}_{k:02d}_{os.path.splitext(nome)[0]}.jpg"
            recortar(os.path.join(a.dados, "images", "test", nome), os.path.join(saida, "erros", arq), c, cor)
            tabelas[tipo].append({"recorte": arq, "imagem": nome, campo: round(valor, 3),
                                  **dict(zip(("x1", "y1", "x2", "y2"), (round(v) for v in ordenada(c))))})
    for tipo, arq, campo in (("fp", "erros_alta_confianca.csv", "confianca"), ("perdido", "perdidos.csv", "area_px")):
        with open(os.path.join(saida, arq), "w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=["recorte", "imagem", campo, "x1", "y1", "x2", "y2"])
            escritor.writeheader()
            escritor.writerows(tabelas[tipo])

    # Referência: chutar sempre a média de carros por foto (fotos reais) do treino
    por_foto = [len([l for l in open(p).read().splitlines() if l.strip()])
                for p in glob.glob(os.path.join(pasta_exp, "labels", "train_reais", "*.txt"))]
    ref = round(statistics.mean(por_foto), 1)
    soma = lambda k: sum(l[k] for l in linhas)   # noqa: E731
    contagem = dict(conf=conf, mae_val=mae_val,
                    mae_teste=statistics.mean(abs(l["erro_contagem"]) for l in linhas),
                    erro_medio_teste=statistics.mean(l["erro_contagem"] for l in linhas),
                    acuracia_ocupacao_teste=statistics.mean(l["ocupacao_real"] == l["ocupacao_prevista"] for l in linhas),
                    referencia_carros_por_foto=ref,
                    mae_referencia=statistics.mean(abs(ref - l["carros_reais"]) for l in linhas),
                    acuracia_ocupacao_referencia=statistics.mean(l["ocupacao_real"] == classe_ocupacao(ref)
                                                                 for l in linhas),
                    imagens_teste=len(linhas), carros_reais_teste=soma("carros_reais"),
                    carros_previstos_teste=soma("carros_previstos"), acertos_teste=soma("acertos"),
                    falsos_positivos_teste=soma("falsos_positivos"), perdidos_teste=soma("perdidos"))
    contagem["precisao_no_limiar"] = soma("acertos") / max(1, soma("acertos") + soma("falsos_positivos"))
    contagem["recall_no_limiar"] = soma("acertos") / max(1, soma("carros_reais"))
    por_tamanho = recall_por_tamanho(carros)
    baseline = avaliar_baseline(a, oficial, extra, saida)
    resumo = dict(oficial=oficial, treino=met["treino"], dados=met["dados"], epoca_best=ep_best, epocas=epocas,
                  pesos=resultado, contagem=contagem, recall_por_tamanho=por_tamanho, baseline=baseline)
    with open(os.path.join(saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    # 3) teste.md, para o relatório
    c = contagem
    md = [f"Modelo oficial: **{oficial['exp']}**, semente {oficial['seed']}, escolhido pela maior média de mAP50-95 "
          f"na validação. Teste: {c['imagens_teste']} fotos de dias que não aparecem no treino nem na validação, "
          f"{c['carros_reais_teste']} carros anotados.", "",
          "| Pesos | Época | mAP50-95 val | P teste | R teste | F1 teste | mAP50 teste | mAP50-95 teste |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {n}.pt | {resultado[n]['epoca']} de {epocas} | {br(resultado[n]['mAP50_95_val'])} | "
           + " | ".join(br(resultado[n][k]) for k in ("P", "R", "F1", "mAP50", "mAP50_95")) + " |"
           for n in ("best", "last")]
    md += comparacao_md(oficial, met, resultado["best"], c, por_tamanho, baseline)
    md += ["", f"Contagem com o best.pt e limiar de confiança {br(conf, 2)}, escolhido na validação (erro absoluto "
           f"médio de {br(mae_val, 1)} carros por foto na validação; o padrão da YOLO é 0,25). Nesse limiar, no teste: "
           f"precisão {br(c['precisao_no_limiar'])}, recall {br(c['recall_no_limiar'])}.", "",
           "| No teste | Modelo | Referência: sempre " + br(ref, 1) + " carros (média do treino) |", "|---|---|---|",
           f"| Erro absoluto médio (carros por foto) | {br(c['mae_teste'], 1)} | {br(c['mae_referencia'], 1)} |",
           f"| Erro médio (negativo = contou menos) | {br(c['erro_medio_teste'], 1)} | "
           f"{br(statistics.mean(ref - l['carros_reais'] for l in linhas), 1)} |",
           f"| Classe de ocupação certa | {c['acuracia_ocupacao_teste']:.0%} | {c['acuracia_ocupacao_referencia']:.0%} |",
           "", "| Foto | Reais | Previstos | Acertos | Falsos positivos | Perdidos | Ocupação real | Ocupação prevista |",
           "|---|---|---|---|---|---|---|---|"]
    md += [f"| {l['imagem']} | {l['carros_reais']} | {l['carros_previstos']} | {l['acertos']} | "
           f"{l['falsos_positivos']} | {l['perdidos']} | {l['ocupacao_real']} | {l['ocupacao_prevista']} |"
           for l in linhas]
    md += ["", "Falsos positivos mais confiantes (recortes em erros/):", "", "| Recorte | Foto | Confiança |",
           "|---|---|---|"] + [f"| {e['recorte']} | {e['imagem']} | {br(e['confianca'], 2)} |" for e in tabelas["fp"]]
    with open(os.path.join(saida, "teste.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # 4) Modelo final
    final = os.path.join(a.resultados, "modelo_final")
    os.makedirs(final, exist_ok=True)
    shutil.copy2(pesos["best"], os.path.join(final, "best.pt"))
    info = dict(oficial, imgsz=imgsz, conf_contagem=conf, classe="carro", preproc=met["dados"]["preproc"],
                uso="YOLO('best.pt').predict(foto, imgsz=imgsz, conf=conf_contagem); carros = len(r.boxes)"
                    + ("; aplique antes o CLAHE do 1_preparar_dataset.py" if met["dados"]["preproc"] == "clahe" else ""))
    with open(os.path.join(final, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    for n in ("best", "last"):
        r = resultado[n]
        print(f"{n}.pt (época {r['epoca']}) no teste: P {r['P']:.3f}  R {r['R']:.3f}  F1 {r['F1']:.3f}  "
              f"mAP50 {r['mAP50']:.3f}  mAP50-95 {r['mAP50_95']:.3f}")
    print(f"contagem (conf {conf:.2f}, escolhido na validação): erro absoluto médio {c['mae_teste']:.1f} carros/foto "
          f"(referência: {c['mae_referencia']:.1f}), ocupação certa em {c['acuracia_ocupacao_teste']:.0%} "
          f"(referência: {c['acuracia_ocupacao_referencia']:.0%})")
    if baseline and not baseline["igual_ao_oficial"]:
        t = baseline["teste"]
        print(f"baseline (base, semente {baseline['seed']}) no teste: P {t['P']:.3f}  R {t['R']:.3f}  F1 {t['F1']:.3f}  "
              f"mAP50 {t['mAP50']:.3f}  mAP50-95 {t['mAP50_95']:.3f}; erro de contagem {baseline['mae_teste']:.1f}")
    elif baseline:
        print("baseline: o modelo oficial é a própria base")
    print("recall por tamanho (oficial): " + ", ".join(
        f"{f}: {v['recall']:.2f} ({v['carros']} carros)" if v["recall"] is not None else f"{f}: sem carros"
        for f, v in por_tamanho.items()))
    print(f"resultados em {saida}; modelo em {final}")


if __name__ == "__main__":
    main()
