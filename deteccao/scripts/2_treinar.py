import os, sys, json, time, shutil, argparse, platform

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))   # o script fica em deteccao/scripts/
sys.path.insert(0, AQUI)
from comum import (BASE, DADOS_BASE, EXPERIMENTOS, SEEDS, f1, epoca_best, treino_falhou, arquivo_data,  # noqa: E402
                   impressao_digital, completar_pastas, saida_utf8)

# Treina os experimentos da busca de hiperparâmetros (EXPERIMENTOS em comum.py) com cada semente e guarda o que o
# relatório precisa em <resultados>/busca/<exp>_s<semente>/ (arquivos pequenos, que podem ir para o git):
#   metricas_val.json  P, R, F1, mAP50 e mAP50-95 do best.pt na VALIDAÇÃO, época do best.pt, tempo e configuração
#   results.csv, results.png, args.yaml  copiados do treino da YOLO
# Os pesos (best.pt, last.pt) ficam em <runs>/<exp>_s<semente>/weights/ (grandes, fora do git).
# - Ordem: todos os experimentos com a semente 0, depois com a 1 e com a 2. Se o tempo acabar no meio, o que já
#   rodou ainda é uma comparação completa, com menos sementes.
# - Treino que já tem metricas_val.json é pulado: rodar o mesmo comando de novo continua a busca de onde parou
#   (um treino interrompido no meio recomeça do zero). Se os rótulos ou a divisão mudaram desde aquele treino
#   (comum.impressao_digital), o script para em vez de misturar datasets.
# - --exp final: treina a combinação escolhida por 3_resumir_busca.py (<resultados>/final.json).
# - --teste-rapido: 1 época com imagens de 320 px, só para conferir a instalação. As notas não valem nada e vão para
#   deteccao/resultados_teste_rapido e deteccao/runs_teste_rapido.
# - --batch: troca o batch de todos os treinos desta chamada (ex.: 4 numa placa com pouca memória). Fica registrado
#   em metricas_val.json; use outras pastas em --resultados e --runs para não misturar com treinos de outro batch.
# - --val-device: onde medir de novo a nota do best.pt (padrão: o mesmo --device). Na GPU AMD (ROCm) essa medida sai
#   errada, então lá use --val-device cpu.
# Uso: python deteccao/scripts/2_treinar.py [--exp base img960 ...] [--seeds 0 1 2] [--device 0] [--workers 4] [--batch 4] [--val-device cpu] [--teste-rapido]
PESOS = os.path.join(RAIZ, "deteccao", "pesos_pre_treinados")   # a YOLO baixa aqui o yolo26n.pt/yolo26s.pt (COCO) na 1ª vez
RAPIDO = dict(epochs=1, imgsz=320, batch=4)


def configuracao(exp, resultados):
    """(argumentos do treino, dados) do experimento; None se o 'final' repetir um experimento já treinado."""
    if exp != "final":
        _, treino, dados = EXPERIMENTOS[exp]
        return {**BASE, **treino}, {**DADOS_BASE, **dados}
    arq = os.path.join(resultados, "final.json")
    if not os.path.exists(arq):
        sys.exit(f"falta {arq}: rode antes python deteccao/scripts/3_resumir_busca.py")
    f = json.load(open(arq, encoding="utf-8"))
    if len(f["escolhidos"]) < 2:
        print(f"final = {f['escolhidos'] or ['base']}: igual a um experimento já treinado, nada a treinar")
        return None
    return {**BASE, **f["treino"]}, {**DADOS_BASE, **f["dados"]}


def maquina():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor()})"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Treina os experimentos da busca de hiperparâmetros (detecção).")
    ap.add_argument("--exp", nargs="+", default=list(EXPERIMENTOS), choices=list(EXPERIMENTOS) + ["final"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--dados", default=os.path.join(RAIZ, "deteccao", "dataset_det"), help="saída do 1_preparar_dataset.py")
    ap.add_argument("--resultados", help="padrão: deteccao/resultados")
    ap.add_argument("--runs", help="padrão: deteccao/runs")
    ap.add_argument("--device", help="ex.: 0 (primeira GPU) ou cpu; padrão: a YOLO escolhe")
    ap.add_argument("--workers", type=int, help="processos que carregam as imagens (padrão da YOLO: 8)")
    ap.add_argument("--batch", type=int, help="troca o batch de todos os treinos (padrão: o do experimento)")
    ap.add_argument("--val-device", help="onde medir a nota do best.pt na validação (padrão: o mesmo --device)")
    ap.add_argument("--teste-rapido", action="store_true", help="1 época, 320 px: só confere a instalação")
    a = ap.parse_args(argv)
    completar_pastas(a)
    saida_utf8()
    a.dados = os.path.abspath(a.dados)
    if not os.path.exists(os.path.join(a.dados, "data.yaml")):
        sys.exit(f"falta o dataset em {a.dados}: rode antes python deteccao/scripts/1_preparar_dataset.py")
    digital = impressao_digital(a.dados)

    import ultralytics
    from ultralytics import YOLO
    extra = {k: v for k, v in (("device", a.device), ("workers", a.workers)) if v is not None}
    if a.teste_rapido:
        extra.setdefault("workers", 0)   # na CPU, abrir os processos demora mais que o treino de 1 época

    for seed in a.seeds:
        for exp in a.exp:
            nome = f"{exp}_s{seed}"
            destino = os.path.join(a.resultados, "busca", nome)
            arq_metricas = os.path.join(destino, "metricas_val.json")
            if os.path.exists(arq_metricas):
                if json.load(open(arq_metricas, encoding="utf-8")).get("dataset") != digital:
                    sys.exit(f"{nome}: o dataset mudou desde este treino (rótulos ou divisão diferentes). Para "
                             f"recomeçar a busca com o dataset novo, apague {os.path.join(a.resultados, 'busca')} e "
                             f"{a.runs}, ou use outras pastas em --resultados e --runs.")
                print(f"{nome}: já treinado, pulando")
                continue
            cfg = configuracao(exp, a.resultados)
            if cfg is None:
                continue
            treino, dados = cfg
            if a.batch:
                treino["batch"] = a.batch
            if a.teste_rapido:
                treino.update(RAPIDO)
            data = arquivo_data(a.dados, dados)
            if not os.path.exists(data):
                sys.exit(f"falta {data}: rode python deteccao/scripts/1_preparar_dataset.py"
                         + (" --clahe" if dados["preproc"] == "clahe" else ""))

            print(f"\n===== {nome}: {treino} {dados} =====", flush=True)
            args = {k: v for k, v in treino.items() if k != "model"}
            t0 = time.time()
            YOLO(os.path.join(PESOS, treino["model"])).train(
                data=data, seed=seed, deterministic=True, project=a.runs, name=nome, exist_ok=True,
                plots=not a.teste_rapido, **args, **extra)
            minutos = (time.time() - t0) / 60

            # Nota do best.pt na validação, medida de novo com model.val (como no manual)
            pasta = os.path.join(a.runs, nome)
            m = YOLO(os.path.join(pasta, "weights", "best.pt")).val(
                data=data, split="val", imgsz=treino["imgsz"], batch=treino["batch"], project=pasta,
                name="val_best", exist_ok=True, plots=False, verbose=False,
                **{**extra, **({"device": a.val_device} if a.val_device else {})})
            p, r = float(m.box.mp), float(m.box.mr)
            ep_best, epocas = epoca_best(os.path.join(pasta, "results.csv"))
            falhou = treino_falhou(os.path.join(pasta, "results.csv"))
            os.makedirs(destino, exist_ok=True)
            for arq in ("results.csv", "results.png", "args.yaml"):
                if os.path.exists(os.path.join(pasta, arq)):
                    shutil.copy2(os.path.join(pasta, arq), destino)
            metricas = dict(exp=exp, seed=seed, P=p, R=r, F1=f1(p, r), mAP50=float(m.box.map50),
                            mAP50_95=float(m.box.map), epoca_best=ep_best, epocas=epocas,
                            tempo_min=round(minutos, 1), falhou=falhou, treino=treino, dados=dados, dataset=digital,
                            teste_rapido=a.teste_rapido, maquina=maquina(), ultralytics=ultralytics.__version__)
            if a.val_device:
                metricas["val_device"] = a.val_device
            with open(arq_metricas, "w", encoding="utf-8") as f:   # por último: a existência dele marca o treino
                json.dump(metricas, f, indent=2, ensure_ascii=False)   # como concluído
            print(f"{nome}: mAP50-95 val {metricas['mAP50_95']:.3f} (best.pt da época {ep_best} de {epocas}), "
                  f"{minutos:.1f} min", flush=True)
            if falhou:
                print(f"AVISO: {nome} falhou ({falhou}). Ele fica registrado, mas o 3_resumir_busca.py o deixa fora "
                      f"da média e da decisão.", flush=True)


if __name__ == "__main__":
    main()
