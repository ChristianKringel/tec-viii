# TEC VIII: ocupação do estacionamento com YOLO

Projeto da disciplina TEC VIII (UFPel). Fotos de um estacionamento, anotadas no CVAT, usadas em duas tarefas: a
classificação diz o nível de ocupação (baixa, meio-termo ou alta) e a detecção acha e conta os carros.

## Estrutura

Cada entrega tem a sua pasta, com os scripts junto dos dados e resultados que eles geram.

| pasta | entrega | o que tem |
| --- | --- | --- |
| `dados/` | 1. dataset | fotos anotadas e rótulos YOLO (`anotacoes/`), fotos novas ainda sem anotação (`anotar/`), `inventario.csv`, `origem_ia.csv` e os scripts `coco_para_yolo.py` (export do CVAT para YOLO) e `desenhar_caixas.py` (desenha as caixas para conferir a anotação) |
| `classificacao/` | 2. classificação | `classificar.py` (classe pela contagem de carros), `dividir_dataset.py` (treino, validação e teste), `remover_carros.py` (cria fotos com menos carros), `rotulos_corrigidos.csv`, imagens por classe (`imagens/`), validação cruzada (`experimentos/`), treino oficial e teste (`avaliacao/`) |
| `deteccao/` | 3. detecção | scripts do detector e dataset de detecção (`dataset_det/`); hoje há dois pipelines, ver `deteccao/README.md` |
| `relatorio/` | 3. detecção | relatório da detecção |
| `apresentacoes/` | 1 e 2 | apresentações em PDF; `html/` tem os originais |
| `disciplina/` | — | material da disciplina: manuais, notebooks, slides e a lista de projetos sugeridos |
| `arquivados/` | — | o que saiu de uso, guardado para consulta: previews das caixas, zips do WhatsApp, export do CVAT, teste da grade de vagas e uma imagem descartada |

## Nomes das imagens

| tipo | padrão | exemplo |
| --- | --- | --- |
| foto real | `AAAA-MM-DD_HH-MM-SS[_n]` | `2026-09-15_08-25-40_1.jpg` |
| inpainting (carros apagados de uma foto real) | `<foto de origem>_inpainting_<baixa\|meio>[_vN]` | `2026-09-15_08-04-10_inpainting_baixa.jpg` |
| editada por IA | `ia_NNN` | `ia_007.jpg` |

- Na foto real, a data e a hora vêm do nome do arquivo original. Nas fotos do WhatsApp é a hora do envio, que pode não
  ser a hora em que a foto foi tirada. O `_n` separa arquivos do mesmo segundo.
- O rótulo `.txt` tem o mesmo nome da imagem.
- `dados/inventario.csv` lista cada imagem com o nome antigo (o do WhatsApp), o tipo, a foto de origem das sintéticas,
  se ela está anotada e em que pastas aparece.
- No CVAT, suba as imagens com o nome novo: o export sai com o nome que a imagem tem lá.

## Como rodar

Da raiz do repositório, com Python 3.9 ou mais novo e `pip install ultralytics opencv-python`.

```bash
# 1. dataset: export do CVAT (COCO) para rótulos YOLO, e as caixas desenhadas para conferir
python dados/coco_para_yolo.py <export_coco.json> dados/anotacoes
python dados/desenhar_caixas.py dados/anotacoes dados/anotacoes/imagens previews

# 2. classificação (o classificar.py recria classificacao/imagens do zero)
python classificacao/classificar.py dados/anotacoes dados/anotacoes/imagens classificacao/imagens
python classificacao/dividir_dataset.py classificacao/imagens classificacao/dataset_cls 0.25 0.25 0
python classificacao/avaliacao/treinar.py classificacao/dataset_cls classificacao/avaliacao/runs
python classificacao/avaliacao/avaliar_teste.py classificacao/dataset_cls classificacao/avaliacao/runs/treino
#    validação cruzada: ver classificacao/experimentos/README.md

# 3. detecção: ver deteccao/README.md

# testes
python -m unittest discover -s classificacao
python -m unittest discover -s deteccao
```
