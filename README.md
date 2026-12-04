# TEC VIII: ocupação do estacionamento com YOLO

Projeto da disciplina TEC VIII (UFPel). Fotos de um estacionamento, anotadas no CVAT, usadas em duas tarefas: a
classificação diz o nível de ocupação (baixa, meio-termo ou alta) e a detecção acha e conta os carros.

## Estrutura

Cada entrega tem a sua pasta, e o código dela fica em `scripts/`. Os scripts têm um número na frente (`1_`, `2_`, ...)
na ordem em que rodam; os sem número são auxiliares ou testes.

| pasta | entrega | o que tem |
| --- | --- | --- |
| `dados/` | 1. dataset | fotos anotadas e rótulos YOLO (`anotacoes/`), fotos ainda sem anotação completa (`anotar/`), `inventario.csv` e `origem_ia.csv`; em `scripts/`, `1_coco_para_yolo.py` (export do CVAT para YOLO) e `2_desenhar_caixas.py` (desenha as caixas para conferir a anotação) |
| `classificacao/` | 2. classificação | `rotulos_corrigidos.csv`, imagens por classe (`imagens/`), resultados da validação cruzada (`experimentos/`) e do treino oficial com o teste (`avaliacao/`); em `scripts/dataset/`, `1_classificar.py` (classe pela contagem de carros), `2_remover_carros.py` (cria fotos com menos carros), `3_origem_ia.py` (acha a foto de origem das imagens editadas por IA) e `4_dividir_dataset.py` (treino, validação e teste); em `scripts/modelo/`, `1_validacao_cruzada.py`, `2_treinar.py` e `3_avaliar_teste.py` |
| `deteccao/` | 3. detecção | em `scripts/`, do `1_preparar_dataset.py` ao `4_avaliar_teste.py`; o que vai para o relatório fica em `resultados/`; ver `deteccao/README.md` |
| `relatorio/` | 3. detecção | relatório da detecção |
| `apresentacoes/` | 1 e 2 | apresentações em PDF; `html/` tem os originais |
| `disciplina/` | — | material da disciplina: manuais, notebooks, slides e a lista de projetos sugeridos |
| `arquivados/` | — | o que saiu de uso, guardado para consulta: o primeiro treino de detecção, como estava (`scripts_primeiro_treinamento_deteccao/`), previews das caixas, zips do WhatsApp, export do CVAT, teste da grade de vagas e uma imagem descartada |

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
python dados/scripts/1_coco_para_yolo.py <export_coco.json> dados/anotacoes
python dados/scripts/2_desenhar_caixas.py dados/anotacoes dados/anotacoes/imagens previews

# 2. classificação (o 1_classificar.py recria classificacao/imagens do zero)
python classificacao/scripts/dataset/1_classificar.py dados/anotacoes dados/anotacoes/imagens classificacao/imagens
#    2_remover_carros.py e 3_origem_ia.py já rodaram: as imagens geradas e o dados/origem_ia.csv estão no git
python classificacao/scripts/dataset/4_dividir_dataset.py classificacao/imagens classificacao/dataset_cls 0.25 0.25 0
python classificacao/scripts/modelo/2_treinar.py classificacao/dataset_cls classificacao/avaliacao/runs
python classificacao/scripts/modelo/3_avaliar_teste.py classificacao/dataset_cls classificacao/avaliacao/runs/treino
#    1_validacao_cruzada.py: ver classificacao/experimentos/README.md

# 3. detecção: ver deteccao/README.md

# testes
python -m unittest discover -s classificacao/scripts
python -m unittest discover -s deteccao/scripts
```
