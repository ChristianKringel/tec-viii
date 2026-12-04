# Detecção de carros (entrega final)

Esta pasta treina e avalia o detector de carros. O dataset sai de `dados/anotacoes/`, a busca de hiperparâmetros roda com
várias sementes, e as escolhas usam só a validação; o teste é usado uma vez, no fim. Tudo que entra no relatório e na
apresentação fica em `deteccao/resultados/`, que vai para o git.

Esta pasta tem **dois pipelines**, e o grupo ainda vai escolher um ou juntar os dois. Este README descreve o primeiro
(`preparar_dataset.py` em diante). O segundo é do Christian: `montar_dataset_deteccao.py` monta o dataset (carro e moto,
divisão por sequências de 20 s) e `resultados.py` avalia o modelo; o treino dele (`treinar.py`) está no `master`. Os
dois gravam em `deteccao/dataset_det/`. O que está lá hoje foi gerado pelo `montar_dataset_deteccao.py`, antes de
apagarmos as fotos repetidas; rodar o `preparar_dataset.py` sem `--saida` apaga ele.

| Arquivo | O que faz |
|---|---|
| `preparar_dataset.py` | monta `deteccao/dataset_det/` (formato YOLO) e, com `--clahe`, a cópia `deteccao/dataset_det_clahe/` |
| `treinar.py` | treina os experimentos da busca, cada um com 3 sementes |
| `resumir_busca.py` | tabela e gráfico da busca; escolhe a combinação final e o modelo oficial |
| `avaliar_teste.py` | avalia o modelo oficial no teste, analisa a contagem e copia o modelo final |
| `comum.py` | regras usadas pelos scripts (divisão, limpeza dos rótulos, regra de decisão da busca) |
| `test_deteccao.py` | testes: `python -m unittest discover -s deteccao -v` |
| `montar_dataset_deteccao.py` | pipeline do Christian: monta `deteccao/dataset_det/` com carro e moto |
| `resultados.py` | pipeline do Christian: mostra precisão, recall e mAP do modelo treinado |

## Decisões deste pipeline

- **Uma classe, `carro`.** As 17 motos ficam de fora: as 10 reais estão todas numa mesma sequência de fotos, então não
  dá para treinar e avaliar essa classe.
- **Uma foto fora** por anotação incompleta: `2026-09-15_08-33-12` (uns 10 carros sem caixa). A `2026-09-15_08-04-24`,
  que tinha o rótulo vazio, foi apagada por ser cópia da `2026-09-15_08-04-25`. Nas anotações foram apagadas 14 caixas
  duplicadas e uma caixa de 1×2 px. O script também descarta sozinho caixas duplicadas (IoU > 0,9) e minúsculas
  (lado < 4 px), caso alguém exporte de novo do CVAT.
- **Divisão por dia**, não pela regra dos 20 s da classificação: na detecção a unidade é o carro, e o mesmo carro na
  mesma vaga, fotografado minutos depois, cairia no treino e no teste. Proporções 50/20/30 contando carros (padrão da
  disciplina); o script testa todas as divisões dos 7 dias e fica com a mais próxima. Resultado: treino = 15/09
  (20 fotos, 724 carros), validação = 08/10, 09/10 e 14/10 (6 fotos, 288), teste = 07/09, 09/09 e 20/10 (8 fotos, 417).
- **Imagens sintéticas** (inpainting e editadas por IA) só no treino, e só quando a foto de origem também está no
  treino; 29 entram, 7 ficam de fora.
- **Busca de hiperparâmetros:** a base é o treino do manual (`yolo26n`, 640 px, 100 épocas, paciência 20, batch 16).
  Cada experimento muda uma coisa: tamanho da imagem (960, 1280), modelo maior (`yolo26s`), rotação de 5°, sem mosaico,
  CLAHE e sem as sintéticas. Cada um roda com as sementes 0, 1 e 2. Uma mudança só conta se superar a base por mais
  que o maior desvio-padrão entre as sementes dos dois. As mudanças vencedoras (a melhor de cada dimensão) são treinadas
  juntas no experimento `final`.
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
   `python -m unittest discover -s deteccao -v`. Tem de terminar em `OK`.
2. **Dataset:** `python deteccao/preparar_dataset.py --clahe`. Confira se a tabela bate com a divisão descrita acima.
3. **Busca:** `python deteccao/treinar.py`. São 24 treinos (8 experimentos × 3 sementes). Cada treino mostra o tempo
   no fim; a busca inteira leva umas 40 vezes o tempo do primeiro treino (`base_s0`), porque os experimentos com
   imagens maiores e o modelo maior são mais lentos.
4. **Resumo:** `python deteccao/resumir_busca.py`. Se ele disser `próximo passo: python deteccao/treinar.py --exp
   final`, rode esse comando e depois o `resumir_busca.py` de novo.
5. **Teste:** `python deteccao/avaliar_teste.py`. Rode uma vez só, no fim; não volte a mexer na busca depois de ver o
   teste.
6. **Levar os resultados:** `deteccao/resultados/` tem as métricas, as tabelas, os gráficos, a galeria e o modelo
   final (`modelo_final/best.pt`). Faça commit e push dessa pasta, ou copie para um pendrive. Os pesos de todos os
   treinos ficam em `deteccao/runs/`, que é grande e fica fora do git.

Os scripts aceitam `--device 0` para escolher a GPU e `--workers N` se o carregamento das imagens der erro de memória.

## Se o tempo for curto

- **Caiu no meio?** Rode o mesmo comando de novo. Treino que já terminou é pulado; o que foi interrompido recomeça do
  zero.
- **A ordem já ajuda:** primeiro todos os experimentos com a semente 0, depois todos com a 1, depois com a 2. O
  `resumir_busca.py` pode rodar a qualquer momento e compara todos nas sementes que todos já têm.
- **Para encurtar,** use menos sementes (`--seeds 0 1`) ou deixe de fora os experimentos mais caros, `img1280` e
  `modelo_s`: `python deteccao/treinar.py --exp base img960 rot5 sem_mosaico clahe so_reais`. Diga no relatório o que
  ficou de fora. Com uma semente só não há desvio-padrão, e qualquer ganho conta como melhora: é uma limitação a
  registrar.

## Sem o laboratório: Google Colab

No Colab (Ambiente de execução → Alterar o tipo → GPU), uma célula por linha. Grave os resultados no Google Drive,
porque a sessão do Colab cai depois de algumas horas e leva junto o que estiver só na máquina dele:

```
from google.colab import drive; drive.mount("/content/drive")
!git clone -b entrega-final https://github.com/ChristianKringel/tec-viii.git
%cd tec-viii
!pip install ultralytics
!python deteccao/preparar_dataset.py --clahe
!python deteccao/treinar.py --resultados /content/drive/MyDrive/tec-viii/resultados --runs /content/drive/MyDrive/tec-viii/runs
!python deteccao/resumir_busca.py --resultados /content/drive/MyDrive/tec-viii/resultados
!python deteccao/avaliar_teste.py --resultados /content/drive/MyDrive/tec-viii/resultados --runs /content/drive/MyDrive/tec-viii/runs
```

Se a sessão cair, abra outra e rode as mesmas células: os treinos já gravados no Drive são pulados. Se o repositório
for privado, o `git clone` pede um token do GitHub.

## Antes do treino: revisão das anotações (opcional)

Nos previews (`arquivados/preview/`, gerados quando as fotos ainda tinham o nome do WhatsApp) aparecem três problemas
que vão pesar no resultado:

- **Escopo:** só os carros dentro do pátio têm caixa. Carros na rua ao lado e carros passando pelo corredor ficaram sem
  caixa, então o modelo erra ao detectá-los (no teste) e aprende que eles são fundo (no treino).
- **Caixas largas:** em algumas fotos, as caixas da fileira da frente estão maiores que os carros e se sobrepõem (por
  exemplo, a metade direita de `2026-09-07_14-17-04_2`).
- **Uma foto excluída** (`2026-09-15_08-33-12`), que pode voltar se for anotada de novo.

Se o grupo decidir revisar, combine antes a regra (por exemplo: "todo carro estacionado dentro do pátio, com a caixa
justa no carro") e aplique a mesma regra a **todas** as fotos reais, não só às que parecerem erradas: corrigir só
onde o modelo errou deixa o teste otimista. Depois exporte do CVAT, converta com `dados/coco_para_yolo.py`, troque os
`.txt` em `dados/anotacoes/`, gere os previews de novo com
`python dados/desenhar_caixas.py dados/anotacoes dados/anotacoes/imagens previews`, tire de `EXCLUIDAS` (em
`preparar_dataset.py`) as fotos que foram anotadas e rode os testes e o `preparar_dataset.py`. Tudo isso **antes** da
busca: mudar os dados depois invalida a comparação. Se alguém mudar os rótulos com a busca já começada, o
`treinar.py` para e avisa; para recomeçar, apague `deteccao/resultados/busca` e `deteccao/runs`. Se não houver tempo
para revisar, os problemas entram como limitações no relatório; a galeria e os recortes de erros do
`avaliar_teste.py` mostram o efeito deles.

## Onde está cada coisa para o relatório

| Seção | Arquivo |
|---|---|
| Dataset e divisão | `deteccao/dataset_det/split.csv` (gerado pelo `preparar_dataset.py`) e a tabela que ele imprime |
| Busca de hiperparâmetros | `resultados/busca.md`, `resultados/busca.png`, `resultados/busca.csv` |
| Curvas de treino | `resultados/busca/<experimento>_s<semente>/results.png` |
| Resultado no teste | `resultados/teste/teste.md`, `resultados/teste/graficos_best/` (matriz de confusão, curva PR) |
| Exemplos de acertos e erros | `resultados/teste/galeria/` |
| Modelo entregue | `resultados/modelo_final/best.pt` e `info.json` (limiar de contagem e como usar) |
