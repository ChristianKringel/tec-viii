# TEC VIII - Ocupação do estacionamento com YOLO

## Estrutura

| pasta | conteúdo |
| --- | --- |
| `dataset/` | fotos originais e `grid.json` (vagas marcadas com `scripts/grid_tool.py`) |
| `annotations/` | rótulos YOLO (`.txt`), `obj.names`, imagens anotadas, export COCO do CVAT (`coco/`) e `rotulos_corrigidos.csv` |
| `preview/` | imagens com as caixas desenhadas (`scripts/draw_check.py`) |
| `classification/` | imagens separadas por classe de ocupação e `classificacao.csv` (`scripts/classify.py`) |
| `extras/` | imagens sintéticas classificadas à mão e `origem_ia.csv` |
| `dataset_det/` | dataset de detecção (carro, moto) gerado por `scripts/make_det_dataset.py` |
| `scripts/` | conversão, classificação, split, remoção de carros e montagem dos datasets |
| `experimentos/` | validação cruzada dos dados sintéticos (ver `experimentos/README.md`) |
| `avaliacao/` | treino oficial e avaliação no teste da classificação |
| `deteccao/` | treino e métricas do modelo de detecção |
| `notebooks/` | notebooks de classificação e detecção |
| `apresentacao/` | slides e PDFs das apresentações |
| `material/` | material da disciplina |

## Pipeline

```bash
python scripts/coco2yolo.py annotations/coco/export-17-nov.json annotations
python scripts/classify.py annotations annotations/imagens classification extras
python scripts/split.py classification dataset_cls 0.25 0.25 0
python scripts/make_det_dataset.py --src annotations --out dataset_det
```

Rode tudo a partir da raiz do repositório.
