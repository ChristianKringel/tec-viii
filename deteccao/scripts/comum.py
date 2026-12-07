import os, re, sys, csv, glob, math, hashlib, itertools, statistics

# Funções usadas pelos scripts de detecção (1_preparar_dataset, 2_treinar, 3_resumir_busca, 4_avaliar_teste).
# Testes: deteccao/scripts/test_deteccao.py
CLASSE = "carro"
BAIXA_MAX, MEIO_MAX = 24, 35            # mesmos limites do classificacao/scripts/dataset/1_classificar.py
CONJUNTOS = ("train", "val", "test")
MIN_PX = 4                              # caixa com lado menor que isso é clique acidental (a menor real tem 11 px)
IOU_DUPLICADA = 0.9                     # duas caixas com IoU acima disso são o mesmo carro anotado duas vezes

# Experimentos da busca: cada um muda UMA coisa em relação à base (aula de pré-processamento: "um parâmetro por
# vez, mesma semente, mesmas épocas"). Os da mesma dimensão competem entre si.
# O treino do manual de detecção, com o otimizador fixo: com optimizer="auto" e tão poucas imagens a YOLO escolhe
# AdamW com lr 0,002, e na primeira busca dois treinos divergiram com ele (perda NaN, best.pt na época 1).
BASE = dict(model="yolo26n.pt", imgsz=640, epochs=100, patience=20, batch=16, optimizer="SGD", lr0=0.01)
DADOS_BASE = dict(preproc="nenhum", dados="todas")
EXPERIMENTOS = {   # nome: (dimensão, mudanças no treino, mudanças nos dados)
    "base":        (None, {}, {}),
    "img960":      ("imgsz", dict(imgsz=960, batch=8), {}),      # carros pequenos: a caixa mediana tem ~30 px em 640
    "img1280":     ("imgsz", dict(imgsz=1280, batch=8), {}),
    "modelo_s":    ("modelo", dict(model="yolo26s.pt"), {}),
    "rot5":        ("aumento_rotacao", dict(degrees=5.0), {}),   # fotos de celular na mão saem um pouco tortas
    "sem_mosaico": ("aumento_mosaico", dict(mosaic=0.0), {}),    # o mosaico encolhe carros que já são pequenos
    "clahe":       ("preproc", {}, dict(preproc="clahe")),       # sol forte x céu encoberto
    "so_reais":    ("dados", {}, dict(dados="reais")),           # sem as imagens de inpainting e de IA
}
SEEDS = (0, 1, 2)


def dia_da_foto(nome):
    """Data AAAA-MM-DD do nome da foto ('2026-09-15_08-04-10', '2026-09-15_08-04-10_1')."""
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})_\d{2}-\d{2}-\d{2}", nome)
    if not m:
        raise ValueError(f"sem data no nome do arquivo: {nome}")
    return "-".join(m.groups())


def origem_inpainting(stem):
    """'<foto>_inpainting_<baixa|meio>[_v<n>]' -> '<foto>'; None se não for imagem de inpainting."""
    m = re.match(r"(.+)_inpainting_(baixa|meio)(_v\d+)?$", stem)
    return m.group(1) if m else None


def eh_sintetica(nome):
    """Imagem gerada (inpainting ou editada por IA), com ou sem extensão."""
    return nome.startswith("ia_") or "_inpainting_" in nome


def escolher_divisao(caixas_por_grupo, alvo=(0.5, 0.2, 0.3)):
    """Põe cada grupo inteiro em train, val ou test. Testa todas as atribuições com os três conjuntos não vazios e
    fica com a de proporções de caixas mais perto do alvo. Determinística: empate fica com a primeira na ordem."""
    grupos = sorted(caixas_por_grupo)
    total = sum(caixas_por_grupo.values())
    melhor = None
    for combo in itertools.product(range(3), repeat=len(grupos)):
        if len(set(combo)) < 3:
            continue
        soma = [0, 0, 0]
        for g, c in zip(grupos, combo):
            soma[c] += caixas_por_grupo[g]
        erro = sum(abs(soma[i] / total - alvo[i]) for i in range(3))
        if melhor is None or erro < melhor[0] - 1e-12:
            melhor = (erro, combo)
    return {g: CONJUNTOS[c] for g, c in zip(grupos, melhor[1])}


def iou(a, b):
    """IoU de duas caixas (x1, y1, x2, y2)."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    uniao = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uniao if uniao > 0 else 0.0


def xyxy(cx, cy, w, h, W, H):
    """Caixa YOLO normalizada -> cantos em pixels."""
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def limpar_rotulos(linhas, nomes, W, H):
    """Linhas de um .txt YOLO -> (linhas só com 'carro', como classe 0; descartes [(motivo, linha)]).
    Saem as outras classes, as caixas com lado < MIN_PX e as duplicadas (IoU > IOU_DUPLICADA com uma que ficou)."""
    ok, caixas, desc = [], [], []
    for linha in linhas:
        p = linha.split()
        if not p:
            continue
        if len(p) != 5:
            raise ValueError(f"linha fora do formato YOLO: {linha!r}")
        c = int(p[0])
        if not 0 <= c < len(nomes):
            raise ValueError(f"classe {c} não está no obj.names: {linha!r}")
        if nomes[c] != CLASSE:
            desc.append((f"classe {nomes[c]}", linha))
            continue
        cx, cy, w, h = map(float, p[1:])
        if w * W < MIN_PX or h * H < MIN_PX:
            desc.append(("caixa minúscula", linha))
            continue
        cx_ = xyxy(cx, cy, w, h, W, H)
        if any(iou(cx_, k) > IOU_DUPLICADA for k in caixas):
            desc.append(("caixa duplicada", linha))
            continue
        caixas.append(cx_)
        ok.append(" ".join(["0"] + p[1:]))
    return ok, desc


def casar(gt, pred, iou_min=0.5):
    """Casa previsões [(caixa, conf)] com caixas reais, da mais confiante para a menos, como no mAP: cada previsão
    fica com a caixa real livre de maior IoU, se IoU >= iou_min. Retorna (pares (i_prev, j_real), fp, fn)."""
    livres, pares, fp = set(range(len(gt))), [], []
    for i in sorted(range(len(pred)), key=lambda i: -pred[i][1]):
        cands = [(iou(pred[i][0], gt[j]), j) for j in livres]
        v, j = max(cands, default=(0.0, None))
        if j is not None and v >= iou_min:
            pares.append((i, j))
            livres.discard(j)
        else:
            fp.append(i)
    return sorted(pares), sorted(fp), sorted(livres)


def escolher_conf(contagens, limiares):
    """contagens: [(carros anotados, [conf de cada caixa prevista])]. Limiar com o menor erro absoluto médio da
    contagem; empate fica com o menor limiar. Retorna (limiar, erro médio)."""
    melhor = None
    for t in limiares:
        mae = sum(abs(sum(c >= t for c in confs) - n) for n, confs in contagens) / len(contagens)
        if melhor is None or mae < melhor[1] - 1e-12:
            melhor = (t, mae)
    return melhor


def classe_ocupacao(n):
    if n <= BAIXA_MAX:
        return "baixa-ocupacao"
    return "meio-termo" if n <= MEIO_MAX else "alta-ocupacao"


def _media_desvio(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def combinar(notas, experimentos, base="base"):
    """notas: {experimento: [mAP50-95 de validação de cada semente]}. Em cada dimensão, fica a mudança com a maior
    média, se ela supera a base por mais que o ruído (o maior desvio entre as sementes dos dois).
    Retorna (mudanças no treino, mudanças nos dados, experimentos escolhidos)."""
    mb, db = _media_desvio(notas[base])
    vencedores = {}
    for nome, v in notas.items():
        dim = experimentos.get(nome, (None,))[0]
        if dim is None:
            continue
        m, d = _media_desvio(v)
        if m - mb > max(db, d) and (dim not in vencedores or m > vencedores[dim][0]):
            vencedores[dim] = (m, nome)
    treino, dados = {}, {}
    for _, nome in vencedores.values():
        treino.update(experimentos[nome][1])
        dados.update(experimentos[nome][2])
    return treino, dados, sorted(n for _, n in vencedores.values())


def sementes_comuns(sementes_por_exp, experimentos):
    """Sementes que todos os experimentos da busca já têm: a decisão compara todos nelas. O final (treinado depois
    da busca) não reduz o conjunto; se faltar semente a ele, ele fica fora da decisão."""
    return set.intersection(*(set(s) for e, s in sementes_por_exp.items() if e in experimentos))


def motivo(nome, notas, experimentos, escolhidos, base="base"):
    """Por que o experimento entrou ou não no final, com a mesma regra do combinar (para a tabela do relatório)."""
    if nome == base:
        return "referência"
    if nome == "final":
        return "combinação: " + " + ".join(sorted(escolhidos))
    if nome in escolhidos:
        return "melhorou além do ruído: entra no final"
    (mb, db), (m, d) = _media_desvio(notas[base]), _media_desvio(notas[nome])
    if m <= mb:
        return "não melhorou"
    if m - mb <= max(db, d):
        return "melhora dentro do ruído entre sementes"
    return "melhorou além do ruído, mas outro da mesma dimensão foi melhor"


def escolher_oficial(notas):
    """O experimento com a maior média de mAP50-95 na validação (o teste não participa da escolha)."""
    return max(notas, key=lambda n: statistics.mean(notas[n]))


def arquivo_data(pasta, dados):
    """data.yaml de um experimento: na cópia com sufixo _clahe se preproc for clahe; data_reais.yaml se dados for
    reais (o treino sem as sintéticas; validação e teste são os mesmos)."""
    pasta = pasta.rstrip("/\\") + ("_clahe" if dados["preproc"] == "clahe" else "")
    return os.path.join(pasta, "data_reais.yaml" if dados["dados"] == "reais" else "data.yaml")


def completar_pastas(a):
    """--resultados e --runs não informados viram deteccao/resultados e deteccao/runs (com --teste-rapido, as versões
    _teste_rapido, para o teste da instalação não se misturar com a busca). Sempre absolutos: um caminho relativo
    em project= a YOLO põe dentro de runs/detect/."""
    sufixo = "_teste_rapido" if a.teste_rapido else ""
    deteccao = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # comum.py fica em deteccao/scripts/
    for campo in ("resultados", "runs"):
        setattr(a, campo, os.path.abspath(getattr(a, campo) or os.path.join(deteccao, campo + sufixo)))


def impressao_digital(pasta):
    """Resumo (sha1) dos rótulos e da divisão de um dataset_det: muda se uma caixa ou uma foto mudar de lugar. Não lê
    os pixels, então a cópia com CLAHE tem a mesma impressão. Serve para não misturar treinos de datasets diferentes."""
    h = hashlib.sha1()
    for p in sorted(glob.glob(os.path.join(pasta, "labels", "*", "*.txt"))):
        h.update(os.path.relpath(p, pasta).replace(os.sep, "/").encode())
        with open(p, "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def saida_utf8():
    """No Windows, com a saída indo para um pipe (Git Bash, log), o print sai em cp1252 e os acentos viram lixo."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def f1(p, r):
    """Média harmônica de precisão e recall (manual de detecção)."""
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


FAIXAS_TAMANHO = ("< 16 px", "16 a 32 px", ">= 32 px")   # lado do carro com a foto reduzida a 640 px no lado maior


def faixa_tamanho(c, W, H, lado_ref=640):
    """Faixa de tamanho de uma caixa xyxy numa foto W x H. O lado é a raiz da área, medido com a foto reduzida a
    lado_ref px no lado maior: a mesma régua para todas as fotos e todos os modelos, seja qual for o imgsz."""
    lado = ((c[2] - c[0]) * (c[3] - c[1])) ** 0.5 * lado_ref / max(W, H)
    return FAIXAS_TAMANHO[0] if lado < 16 else FAIXAS_TAMANHO[1] if lado < 32 else FAIXAS_TAMANHO[2]


def recall_por_tamanho(carros):
    """carros: [(faixa, acertou)] de cada carro anotado -> {faixa: {carros, acertos, recall}}, na ordem das faixas."""
    out = {}
    for faixa in FAIXAS_TAMANHO:
        acertos = [ok for f, ok in carros if f == faixa]
        out[faixa] = dict(carros=len(acertos), acertos=sum(acertos),
                          recall=sum(acertos) / len(acertos) if acertos else None)
    return out


def escolher_baseline(notas_por_semente):
    """notas_por_semente: {semente: (mAP50-95 de validação, motivo da falha ou None)} da base. Mesma regra do modelo
    oficial: a semente de maior nota na validação, entre as que não falharam. None se todas falharam."""
    ok = {s: n for s, (n, falhou) in notas_por_semente.items() if not falhou}
    return max(ok, key=lambda s: (ok[s], -s)) if ok else None


def _nao_finitos(linha, prefixos):
    return [k for k, v in linha.items() if k.startswith(prefixos) and not math.isfinite(float(v))]


def treino_falhou(arq_results_csv):
    """Motivo pelo qual o treino falhou, ou None. Falhou se o best.pt ficou na 1ª época (o treino nunca melhorou e a
    parada antecipada o encerrou depois da paciência), se alguma métrica de validação virou NaN, ou se a perda de
    validação terminou em NaN. Um treino assim não mede a configuração e não pode entrar na média da busca.
    Perda NaN numa época do meio, com o treino se recuperando depois, não é falha (ver instabilidade)."""
    with open(arq_results_csv, encoding="utf-8") as f:
        linhas = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    for r in linhas:
        for k in _nao_finitos(r, ("metrics/",)):
            return f"{k} = {r[k]} na época {int(float(r['epoch']))}"
    for k in _nao_finitos(linhas[-1], ("val/",)):
        return f"{k} = {linhas[-1][k]} na última época"
    ep, epocas = epoca_best(arq_results_csv)
    if ep <= 1 < epocas:
        return f"best.pt na época {ep} de {epocas}: o treino nunca melhorou"
    return None


def instabilidade(arq_results_csv):
    """Épocas em que a perda de validação virou NaN e o treino se recuperou depois (aviso, não falha)."""
    with open(arq_results_csv, encoding="utf-8") as f:
        linhas = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return [int(float(r["epoch"])) for r in linhas[:-1] if _nao_finitos(r, ("val/",))]


def epoca_best(arq_results_csv):
    """(época salva no best.pt, épocas treinadas), lidas do results.csv da YOLO. O best.pt é a época de maior
    mAP50-95 na validação; num empate a YOLO regrava o arquivo, então vale a última época empatada."""
    with open(arq_results_csv, encoding="utf-8") as f:
        linhas = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    nota = [float(r["metrics/mAP50-95(B)"]) for r in linhas]
    melhor = max(i for i in range(len(nota)) if nota[i] == max(nota))
    return int(float(linhas[melhor]["epoch"])), int(float(linhas[-1]["epoch"]))
