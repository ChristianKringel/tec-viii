# Detecção de carros (entrega final)

Esta pasta treina e avalia o detector de carros. O dataset sai de `dados/anotacoes/`, a busca de hiperparâmetros roda com
várias sementes, e as escolhas usam só a validação; o teste é usado uma vez, no fim. Tudo que entra no relatório e na
apresentação fica em `deteccao/resultados/`, que vai para o git.

Os scripts ficam em `deteccao/scripts/`, numerados na ordem em que rodam. O primeiro treino de detecção do grupo (do
Christian: carro e moto, divisão por sequências de 20 s) está guardado, como estava, em
`arquivados/scripts_primeiro_treinamento_deteccao/`.

| Arquivo | O que faz |
|---|---|
| `scripts/1_preparar_dataset.py` | monta `deteccao/dataset_det/` (formato YOLO) e, com `--clahe`, a cópia `deteccao/dataset_det_clahe/` |
| `scripts/2_treinar.py` | treina os experimentos da busca, cada um com 3 sementes |
| `scripts/3_resumir_busca.py` | tabela e gráfico da busca; escolhe a combinação final e o modelo oficial |
| `scripts/4_avaliar_teste.py` | avalia no teste o modelo oficial e o baseline (a base da busca), analisa a contagem e o recall por tamanho do carro e copia o modelo final |
| `scripts/comum.py` | regras usadas pelos scripts (divisão, limpeza dos rótulos, regra de decisão da busca) |
| `scripts/test_deteccao.py` | testes: `python -m unittest discover -s deteccao/scripts -v` |

## Decisões deste pipeline

- **Uma classe, `carro`.** As 30 motos (classe `moto` no CVAT) ficam de fora: são poucas e de só dois dias (09/09 e
  15/09), então não dá para treinar e avaliar essa classe.
- **Todas as fotos de `dados/anotacoes/` entram.** A `2026-09-15_08-33-12`, com uns 10 carros sem caixa, foi
  descartada. A `2026-09-15_08-04-24`,
  que tinha o rótulo vazio, foi apagada por ser cópia da `2026-09-15_08-04-25`. Nas anotações foram apagadas 14 caixas
  duplicadas e uma caixa de 1×2 px. O script também descarta sozinho caixas duplicadas (IoU > 0,9) e minúsculas
  (lado < 4 px), caso alguém exporte de novo do CVAT. As anotações passaram por uma revisão em 07/12 (ver
  "Revisão das anotações" abaixo).
- **Divisão por dia**, não pela regra dos 20 s da classificação: na detecção a unidade é o carro, e o mesmo carro na
  mesma vaga, fotografado minutos depois, cairia no treino e no teste. Proporções 50/20/30 contando carros (padrão da
  disciplina); o script testa todas as divisões dos 10 dias e fica com a mais próxima. Resultado, com as anotações
  revisadas: treino = 09/09 e 15/09 (21 fotos, 812 carros), validação = 09/10, 20/10 e 27/11 (13 fotos, 326),
  teste = 07/09, 08/10, 14/10, 25/11 e 26/11 (10 fotos, 486).
- **Imagens sintéticas** (inpainting e editadas por IA) só no treino, e só quando a foto de origem também está no
  treino; 29 entram, 7 ficam de fora.
- **Busca de hiperparâmetros:** a base é o treino do manual (`yolo26n`, 640 px, 100 épocas, paciência 20, batch 16),
  com o otimizador fixo em SGD com `lr0=0.01`. Com `optimizer=auto`, a YOLO escolhia AdamW com lr 0,002, e na primeira
  busca dois treinos divergiram (`modelo_s_s1` e `so_reais_s1`: perda NaN e best.pt na época 1).
  Cada experimento muda uma coisa: tamanho da imagem (960, 1280), modelo maior (`yolo26s`), rotação de 5°, sem mosaico,
  CLAHE e sem as sintéticas. Cada um roda com as sementes 0, 1 e 2. Uma mudança só conta se superar a base por mais
  que o maior desvio-padrão entre as sementes dos dois. As mudanças vencedoras (a melhor de cada dimensão) são treinadas
  juntas no experimento `final`.
- **Treino que falhou** (best.pt na 1ª época, métrica NaN ou perda de validação NaN no fim; `comum.treino_falhou`)
  aparece na tabela da busca, mas fica fora da média, da decisão e da escolha do oficial: ele não mede a configuração.
  Perda NaN numa época do meio, com o treino se recuperando depois, só gera um aviso.
- **Modelo oficial:** o experimento com o maior mAP50-95 médio na validação e, dentro dele, a semente com a maior nota.
  Para contar carros, o limiar de confiança também é escolhido na validação.

## Passo a passo na máquina do treino

Precisa de Python 3.9 ou mais novo e, de preferência, uma GPU NVIDIA. Os comandos rodam da raiz do repositório.

```
git clone -b entrega-final https://github.com/ChristianKringel/tec-viii.git   (já tem o repositório? git checkout entrega-final e git pull)
cd tec-viii
python -m venv .venv-yolo
.venv-yolo\Scripts\activate                                     (Linux/Mac: source .venv-yolo/bin/activate)
pip install ultralytics opencv-python
python -c "import torch; print(torch.cuda.is_available())"
```

Se a última linha mostrar `False` numa máquina com GPU NVIDIA, o `pip` instalou o PyTorch sem CUDA: instale a versão
com CUDA pelo comando que aparece em <https://pytorch.org/get-started/locally/> e confira de novo.

1. **Testes** (1 a 2 minutos). O último treina 1 época de verdade e confere toda a cadeia:
   `python -m unittest discover -s deteccao/scripts -v`. Tem de terminar em `OK`.
2. **Dataset:** `python deteccao/scripts/1_preparar_dataset.py --clahe`. Confira se a tabela bate com a divisão
   descrita acima.
3. **Busca:** `python deteccao/scripts/2_treinar.py`. São 24 treinos (8 experimentos × 3 sementes). Cada treino mostra
   o tempo no fim; a busca inteira leva umas 40 vezes o tempo do primeiro treino (`base_s0`), porque os experimentos
   com imagens maiores e o modelo maior são mais lentos.
4. **Resumo:** `python deteccao/scripts/3_resumir_busca.py`. Se ele disser
   `próximo passo: python deteccao/scripts/2_treinar.py --exp final`, rode esse comando e depois o
   `3_resumir_busca.py` de novo.
5. **Teste:** `python deteccao/scripts/4_avaliar_teste.py`. Rode uma vez só, no fim; não volte a mexer na busca depois
   de ver o teste.
6. **Levar os resultados:** `deteccao/resultados/` tem as métricas, as tabelas, os gráficos, a galeria e o modelo
   final (`modelo_final/best.pt`). Faça commit e push dessa pasta, ou copie para um pendrive. Os pesos de todos os
   treinos ficam em `deteccao/runs/`, que é grande e fica fora do git.

Os scripts aceitam `--device 0` para escolher a GPU e `--workers N` se o carregamento das imagens der erro de memória.

## Se o tempo for curto

- **Caiu no meio?** Rode o mesmo comando de novo. Treino que já terminou é pulado; o que foi interrompido recomeça do
  zero.
- **A ordem já ajuda:** primeiro todos os experimentos com a semente 0, depois todos com a 1, depois com a 2. O
  `3_resumir_busca.py` pode rodar a qualquer momento e compara todos nas sementes que todos já têm.
- **Para encurtar,** use menos sementes (`--seeds 0 1`) ou deixe de fora os experimentos mais caros, `img1280` e
  `modelo_s`: `python deteccao/scripts/2_treinar.py --exp base img960 rot5 sem_mosaico clahe so_reais`. Diga no
  relatório o que ficou de fora. Com uma semente só não há desvio-padrão, e qualquer ganho conta como melhora: é uma
  limitação a registrar.

## Sem o laboratório: Google Colab

No Colab (Ambiente de execução → Alterar o tipo → GPU), uma célula por linha. Grave os resultados no Google Drive,
porque a sessão do Colab cai depois de algumas horas e leva junto o que estiver só na máquina dele:

```
from google.colab import drive; drive.mount("/content/drive")
!git clone -b entrega-final https://github.com/ChristianKringel/tec-viii.git
%cd tec-viii
!pip install ultralytics
!python deteccao/scripts/1_preparar_dataset.py --clahe
!python deteccao/scripts/2_treinar.py --resultados /content/drive/MyDrive/tec-viii/resultados --runs /content/drive/MyDrive/tec-viii/runs
!python deteccao/scripts/3_resumir_busca.py --resultados /content/drive/MyDrive/tec-viii/resultados
!python deteccao/scripts/4_avaliar_teste.py --resultados /content/drive/MyDrive/tec-viii/resultados --runs /content/drive/MyDrive/tec-viii/runs
```

Se a sessão cair, abra outra e rode as mesmas células: os treinos já gravados no Drive são pulados. Se o repositório
for privado, o `git clone` pede um token do GitHub.

## Reprodutibilidade: GPU AMD (RX 6600)

A busca oficial rodou numa RTX 3050 Laptop. Para conferir se o resultado depende da placa, o `img1280` e o `final`
foram treinados de novo numa RX 6600 (8 GB, Linux, ROCm), com 3 sementes cada. Os resultados ficam em
`deteccao/resultados_rx6600/`, separados dos oficiais e fora de qualquer decisão:

| Experimento | Placa | Batch | mAP50-95 val (3 sementes) | Min por treino |
|---|---|---|---|---|
| img1280 | RTX 3050 Laptop | 8 | 0,802 ± 0,004 | 35,8 |
| img1280 | RX 6600 | 8 | 0,801 ± 0,004 | 9,5 |
| final | RTX 3050 Laptop | 8 | 0,820 ± 0,004 | 115,5 |
| final | RX 6600 | 4 | 0,820 ± 0,004 | 11,9 |

Mesma configuração, mesma nota (diferença de até 0,001 por semente). O `final` com batch 8 não cabe nos 8 GB da RX
6600; com batch 4 (`--batch 4`) a nota foi a mesma.

Para rodar numa GPU AMD no Linux: PyTorch para ROCm numa venv à parte (`.venv-rocm`, fora do git) e

```
HSA_OVERRIDE_GFX_VERSION=10.3.0 CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11 \
MIOPEN_FIND_MODE=FAST .venv-rocm/bin/python deteccao/scripts/2_treinar.py --device 0 --val-device cpu ...
```

- `HSA_OVERRIDE_GFX_VERSION=10.3.0`: a RX 6600 (gfx1032) não está na lista oficial do ROCm.
- `CPLUS_INCLUDE_PATH`: o MIOpen compila kernels na hora e não acha os headers C++ se o GCC mais novo instalado não
  tiver o `libstdc++-dev` (aqui, o 12 sem headers; os do 11 servem).
- `--val-device cpu`: a validação separada do best.pt na GPU AMD dá notas erradas (perto de 0,02) ou quebra. O treino
  em si está certo; a nota é medida na CPU. Pelo mesmo motivo, rode o `4_avaliar_teste.py` com `--device cpu`.

## Revisão das anotações

**Regra do grupo:** conta todo carro **estacionado** no pátio, incluindo a borda direita, perto do muro grafitado e do
contêiner azul. Não contam os carros na rua nem os que estão circulando pelo pátio. Motos são da classe `moto`.

**Revisão de 07/12.** O modelo da primeira busca rodou em todas as fotos e as discordâncias com a anotação foram
conferidas uma a uma na imagem. Mudou o seguinte em `dados/anotacoes/`:

- **13 motos estavam como `carro`** e passaram para `moto`: 8 em `2026-09-09_23-46-09` e 5 em
  `2026-09-15_08-04-10`.
- **48 carros estacionados sem caixa** ganharam caixa em 19 fotos reais. A maioria fica na borda direita (fotos de
  15/09, 25/11 e 26/11); dois ficam atrás da árvore em frente ao prédio (`2026-09-07_14-17-04_2` e
  `2026-10-20_09-36-13`). A caixa é a prevista pelo modelo, conferida na imagem.
- **5 carros em imagens de inpainting** que não foram apagados, mas tinham perdido a caixa, ganharam caixa
  (`2026-09-07_15-13-08_inpainting_meio` e `2026-09-15_08-06-39_inpainting_baixa`).

As correções foram feitas direto nos `.txt`, **não no CVAT**: repita-as lá antes de exportar de novo, senão a exportação
desfaz a revisão. Os resultados em `deteccao/resultados/` são da busca feita **antes** da revisão; com os rótulos novos,
apague `deteccao/resultados/busca` e `deteccao/runs` e rode a busca de novo (o `2_treinar.py` para e avisa se encontrar
treinos feitos com rótulos antigos).

**Ainda falta, à mão no CVAT:**

- **Caixas largas:** as caixas da fileira da frente na metade direita de `2026-09-07_14-17-04_2` são maiores que os
  carros e se sobrepõem; o modelo prevê a caixa justa, que não chega a IoU 0,5, e o mesmo carro conta como falso positivo
  e como perdido.
- **Borda direita:** o modelo antigo aprendeu a ignorar essa área, então pode ter deixado passar carros que a revisão
  não pegou (por exemplo, o carro escuro ao lado do vermelho, à direita, em `2026-09-15_08-04-25`). Vale uma passada
  manual na borda direita das fotos de 15/09, 25/11 e 26/11.
- **Casos duvidosos que ficaram sem caixa:** o carro preto perto da entrada em `2026-10-08_18-38-27` (estacionado ou
  manobrando?) e os carros cortados na borda direita de `2026-09-15_08-25-40` e `2026-11-26_11-19-52`.

Aplique a regra a **todas** as fotos reais, não só às que parecerem erradas, e faça tudo **antes** da busca: mudar os
dados depois invalida a comparação. Depois de corrigir no CVAT, exporte, converta com `dados/scripts/1_coco_para_yolo.py`,
troque os `.txt` em `dados/anotacoes/`, gere os previews com
`python dados/scripts/2_desenhar_caixas.py dados/anotacoes dados/anotacoes/imagens previews` e rode os testes e o
`1_preparar_dataset.py`.

## Onde está cada coisa para o relatório

| Seção | Arquivo |
|---|---|
| Dataset e divisão | `deteccao/dataset_det/split.csv` (gerado pelo `1_preparar_dataset.py`) e a tabela que ele imprime |
| Busca de hiperparâmetros | `resultados/busca.md`, `resultados/busca.png`, `resultados/busca.csv` |
| Curvas de treino | `resultados/busca/<experimento>_s<semente>/results.png` |
| Resultado no teste | `resultados/teste/teste.md`, `resultados/teste/graficos_best/` (matriz de confusão, curva PR) |
| Baseline x proposto | tabela de comparação no `resultados/teste/teste.md`; gráficos do baseline em `resultados/teste/baseline/graficos_best/` e contagem por foto em `resultados/teste/baseline/previsoes_teste.csv` |
| Padrões de erro por tamanho | tabela de recall por tamanho do carro no `resultados/teste/teste.md` (e `recall_por_tamanho` no `resumo.json`) |
| Exemplos de acertos e erros | `resultados/teste/galeria/` |
| Modelo entregue | `resultados/modelo_final/best.pt` e `info.json` (limiar de contagem e como usar) |
