import os, sys, csv, json, glob, argparse, statistics

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from comum import (BASE, DADOS_BASE, EXPERIMENTOS, combinar, motivo, escolher_oficial,  # noqa: E402
                   sementes_comuns, completar_pastas, saida_utf8, treino_falhou, instabilidade)

# Junta os treinos da busca (<resultados>/busca/*/metricas_val.json) e decide olhando só a VALIDAÇÃO:
# - final.json: as mudanças que superaram a base por mais que o ruído entre sementes, a melhor de cada dimensão
#   (comum.combinar). Com duas ou mais, treine a combinação: python deteccao/scripts/2_treinar.py --exp final
# - oficial.json: o experimento de maior mAP50-95 médio e, dentro dele, a semente de maior nota. O best.pt dessa
#   semente é o modelo oficial, que o 4_avaliar_teste.py leva ao teste.
# - busca.csv (um treino por linha), busca.md (tabela para o relatório) e busca.png (gráfico).
# Busca interrompida: a decisão compara todos nas sementes que todos já têm (comum.sementes_comuns); para usar as
# outras, complete a busca com o mesmo comando do 2_treinar.py e rode este script de novo.
# Rode de novo depois do --exp final, para o final entrar na tabela e na escolha do oficial.
# Treino que falhou (comum.treino_falhou: best.pt na 1ª época, métrica NaN ou perda NaN no fim) fica na tabela, mas
# fora da média, da decisão e da escolha do oficial: ele não mede a configuração, só mostra que o treino divergiu.
# Uso: python deteccao/scripts/3_resumir_busca.py [--resultados deteccao/resultados] [--teste-rapido]
COLUNAS_CSV = ("exp", "seed", "P", "R", "F1", "mAP50", "mAP50_95", "epoca_best", "epocas", "tempo_min", "maquina",
               "falhou")
# Cores do gráfico (paleta de referência da skill de visualização): destaque em azul, o resto em cinza
AZUL, CINZA, TINTA, TINTA2, GRADE, EIXO = "#257de0", "#8a8a8a", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def media_desvio(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def br(x, casas=3, sinal=False):
    return f"{x:{'+' if sinal else ''}.{casas}f}".replace(".", ",")


def descricao(nome, runs):
    if nome == "base":
        return (f"{BASE['model'][:-3]}, {BASE['imgsz']} px, {BASE['epochs']} épocas, paciência {BASE['patience']}, "
                f"batch {BASE['batch']}, {BASE['optimizer']} com lr0 {str(BASE['lr0']).replace('.', ',')}")
    if nome in EXPERIMENTOS:
        _, treino, dados = EXPERIMENTOS[nome]
    else:   # final: o que foi treinado de fato, gravado no metricas_val.json
        treino = {k: v for k, v in runs[0]["treino"].items() if BASE.get(k) != v}
        dados = {k: v for k, v in runs[0]["dados"].items() if DADOS_BASE.get(k) != v}
    return ", ".join(f"{k}={v}" for k, v in {**treino, **dados}.items())


def grafico(ordem, notas, destaque, oficial, arq):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"]})
    ordem = sorted(ordem, key=lambda e: statistics.mean(notas[e]))   # a maior nota fica no alto
    altura = 0.42 * len(ordem) + 1.9
    fig, ax = plt.subplots(figsize=(8, altura), dpi=200)
    mb = statistics.mean(notas["base"])
    ax.axvline(mb, color=TINTA2, lw=1, zorder=1)
    for y, e in enumerate(ordem):
        m, d = media_desvio(notas[e])
        cor = TINTA if e == "base" else (AZUL if e in destaque else CINZA)
        ax.plot([m - d, m + d], [y, y], color=cor, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(notas[e], [y] * len(notas[e]), s=22, color=cor, alpha=0.35, linewidths=0, zorder=3)
        ax.scatter([m], [y], s=64, color=cor, edgecolors="white", linewidths=1.5, zorder=4)
        if e in ("base", oficial):
            ax.annotate(br(m) + ("  (oficial)" if e == oficial else ""), (m + d, y), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TINTA)
    ax.set_yticks(range(len(ordem)))
    ax.set_yticklabels([f"{e}  ({len(notas[e])}×)" for e in ordem], fontsize=9, color=TINTA)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: br(x, 2)))
    ax.tick_params(axis="x", labelsize=8, colors=TINTA2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRADE, lw=1)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(EIXO)
    ax.set_xlabel("mAP50-95 na validação", fontsize=9, color=TINTA2)
    ax.set_ylim(-0.7, len(ordem) - 0.3)
    legenda = [Line2D([], [], marker="o", ls="", color=TINTA, label="base"),
               Line2D([], [], marker="o", ls="", color=AZUL, label="escolhido para o final (e o final)"),
               Line2D([], [], marker="o", ls="", color=CINZA, label="não escolhido (motivo em busca.md)")]
    ax.legend(handles=legenda, loc="lower right", fontsize=8, frameon=False, labelcolor=TINTA2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / altura))   # espaço no alto para o título e o subtítulo
    fig.text(0.01, 1 - 0.3 / altura, "Busca de hiperparâmetros: uma mudança por vez em relação à base",
             fontsize=11, color=TINTA, va="bottom")
    fig.text(0.01, 1 - 0.36 / altura, "ponto: média das sementes · traço: ±1 desvio-padrão · pontos claros: cada "
             "semente · (n×): sementes · linha vertical: média da base", fontsize=8, color=TINTA2, va="top")
    fig.savefig(arq)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Resume a busca de hiperparâmetros e escolhe o modelo oficial.")
    ap.add_argument("--resultados", help="padrão: deteccao/resultados")
    ap.add_argument("--teste-rapido", action="store_true", help="lê deteccao/resultados_teste_rapido")
    a = ap.parse_args(argv)
    a.runs = None
    completar_pastas(a)
    saida_utf8()

    por_exp = {}
    for arq in sorted(glob.glob(os.path.join(a.resultados, "busca", "*", "metricas_val.json"))):
        r = json.load(open(arq, encoding="utf-8"))
        res = os.path.join(os.path.dirname(arq), "results.csv")   # recalcula: vale também para treinos antigos
        r["falhou"] = treino_falhou(res) if os.path.exists(res) else r.get("falhou")
        r["instavel"] = instabilidade(res) if os.path.exists(res) else []
        por_exp.setdefault(r["exp"], []).append(r)
    if "base" not in por_exp:
        sys.exit(f"nenhum treino da base em {a.resultados}/busca: rode antes python deteccao/scripts/2_treinar.py")
    digitais = {str(r.get("dataset")) for rs in por_exp.values() for r in rs}
    if len(digitais) > 1:
        sys.exit(f"os treinos em {a.resultados}/busca usaram datasets diferentes ({', '.join(sorted(digitais))}): "
                 f"refaça a busca com um dataset só")
    for rs in por_exp.values():
        rs.sort(key=lambda r: r["seed"])
    sementes = sementes_comuns({e: {r["seed"] for r in rs} for e, rs in por_exp.items()}, EXPERIMENTOS)
    # na decisão, todos contam só com as sementes que todos já têm (mesma comparação para todos)
    usados = {e: [r for r in rs if r["seed"] in sementes] for e, rs in por_exp.items()}
    ok = lambda rs: [r for r in rs if not r["falhou"]]   # noqa: E731  (treinos que contam na média)
    notas = {e: [r["mAP50_95"] for r in ok(rs)] for e, rs in usados.items()
             if {r["seed"] for r in rs} == sementes and ok(rs)}
    if "base" not in notas:
        sys.exit("todos os treinos da base falharam ou faltam sementes: veja os results.csv em busca/")
    fora = [f"{e}_s{r['seed']}" for e, rs in por_exp.items() for r in rs if r["seed"] not in sementes]
    usados = {e: usados[e] if e in notas else por_exp[e] for e in por_exp}   # final incompleto: mostra o que há

    treino, dados, escolhidos = combinar(notas, EXPERIMENTOS)
    with open(os.path.join(a.resultados, "final.json"), "w", encoding="utf-8") as f:
        json.dump(dict(treino=treino, dados=dados, escolhidos=escolhidos), f, indent=2)
    oficial = escolher_oficial(notas)
    melhor = max(ok(usados[oficial]), key=lambda r: r["mAP50_95"])
    m, d = media_desvio(notas[oficial])
    with open(os.path.join(a.resultados, "oficial.json"), "w", encoding="utf-8") as f:
        json.dump(dict(exp=oficial, seed=melhor["seed"], pasta=f"{oficial}_s{melhor['seed']}",
                       mAP50_95_val=melhor["mAP50_95"], mAP50_95_val_media=m, mAP50_95_val_desvio=d,
                       sementes=sorted(sementes)), f, indent=2)

    with open(os.path.join(a.resultados, "busca.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUNAS_CSV)
        for e in por_exp:
            for r in por_exp[e]:
                w.writerow([r[c] or "" if c == "falhou" else r[c] for c in COLUNAS_CSV])

    ordem = ["base"] + [e for e in EXPERIMENTOS if e in por_exp and e != "base"] + (["final"] * ("final" in por_exp))
    mb = statistics.mean(notas["base"])
    linhas = ["| Experimento | O que muda | mAP50-95 val (média ± dp) | Diferença p/ base | mAP50 val | F1 val "
              "| Época do best | Min por treino | Decisão |", "|" + "---|" * 9]
    print(f"\n{'experimento':14s}{'sem.':>5s}{'mAP50-95':>10s}{'dp':>7s}{'dif.':>8s}  decisão")
    for e in ordem:
        falhos = [r for r in usados[e] if r["falhou"]]
        rs = ok(usados[e]) or usados[e]   # se todos falharam, a linha mostra as notas deles, marcadas como falha
        me, de = media_desvio([r["mAP50_95"] for r in rs])
        if e in notas:
            dec = motivo(e, notas, EXPERIMENTOS, escolhidos)
        elif not ok(usados[e]):
            dec = "todos os treinos falharam, fora da decisão"
        else:
            dec = "incompleto: faltam sementes, fora da decisão"
        if falhos and ok(usados[e]):
            dec += (f"; falhou e ficou fora da média: "
                    + ", ".join(f"semente {r['seed']} ({r['falhou']})" for r in falhos))
        if e == oficial:
            dec += " (**oficial**)"
        med = lambda k: statistics.mean(r[k] for r in rs)   # noqa: E731
        linhas.append(f"| {e} | {descricao(e, rs)} | {br(me)} ± {br(de)} | "
                      f"{'—' if e == 'base' else br(me - mb, sinal=True)} | {br(med('mAP50'))} | {br(med('F1'))} | "
                      f"{br(med('epoca_best'), 0)} de {br(med('epocas'), 0)} | {br(med('tempo_min'), 1)} | {dec} |")
        print(f"{e:14s}{len(rs):5d}{me:10.3f}{de:7.3f}{me - mb:+8.3f}  {dec.replace('**', '')}")
    n = len(sementes)
    nota_fora = f" Ainda fora da comparação (falta a mesma semente nos outros): {', '.join(fora)}." if fora else ""
    todos_falhos = [f"{e}_s{r['seed']}" for e, rs in por_exp.items() for r in rs if r["falhou"]]
    if todos_falhos:
        nota_fora += (f" Treinos que falharam (best.pt na 1ª época ou perda NaN), fora das médias e da decisão: "
                      f"{', '.join(todos_falhos)}.")
    with open(os.path.join(a.resultados, "busca.md"), "w", encoding="utf-8") as f:
        f.write(f"Busca de hiperparâmetros: cada experimento muda uma coisa em relação à base. Comparação com "
                f"{n} semente{'s' * (n > 1)} ({', '.join(map(str, sorted(sementes)))}) por experimento.{nota_fora} "
                f"Notas do best.pt na validação; o teste não participa de nenhuma escolha. Ruído = maior "
                f"desvio-padrão entre as sementes da base e do experimento.\n\n" + "\n".join(linhas) + "\n")
    grafico(ordem, {e: [r["mAP50_95"] for r in (ok(usados[e]) or usados[e])] for e in ordem},
            set(escolhidos) | {"final"}, oficial,
            os.path.join(a.resultados, "busca.png"))

    if todos_falhos:
        print(f"\nAVISO: treinos que falharam, fora das médias: {', '.join(todos_falhos)}. Veja o results.csv de cada "
              f"um; se for a mesma configuração em várias sementes, o problema é a configuração.")
    instaveis = [f"{e}_s{r['seed']} (épocas {r['instavel'][0]} a {r['instavel'][-1]})"
                 for e, rs in por_exp.items() for r in rs if r["instavel"] and not r["falhou"]]
    if instaveis:
        print(f"\nAVISO: perda de validação NaN no meio do treino, que depois se recuperou: {', '.join(instaveis)}")
    if fora:
        print(f"\nAVISO: fora da comparação até os outros experimentos terem a mesma semente: {', '.join(fora)}")
    print(f"\nfinal.json: {escolhidos or 'nenhuma mudança superou a base'}")
    if len(escolhidos) >= 2 and "final" not in por_exp:
        print("próximo passo: python deteccao/scripts/2_treinar.py --exp final   (e depois rode este script de novo)")
    print(f"oficial: {oficial}, semente {melhor['seed']} (mAP50-95 val {melhor['mAP50_95']:.3f}; "
          f"média {m:.3f} ± {d:.3f})")
    print(f"tabela e gráfico em {a.resultados}")


if __name__ == "__main__":
    main()
