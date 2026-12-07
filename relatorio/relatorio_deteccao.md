# Detecção de carros no estacionamento do Campus Anglo: metodologia

TEC VIII, UFPel. Christian Kringel, Henrique Versiani, Thiago Mazzoni e Vinicius Hallmann.

> Rascunho. Os trechos marcados com **[RESULTADO]** dependem do treino, que vai ser refeito; os números e as figuras
> saem de `deteccao/resultados/` (ver `deteccao/README.md`). O resto descreve o que já está decidido e implementado.

## 1. Problema

O objetivo é estimar a ocupação do estacionamento do Campus Anglo a partir de fotos. Na entrega anterior, cada foto
foi classificada inteira em três classes pela contagem de carros: baixa (até 24), meio-termo (25 a 35) e alta
ocupação (36 ou mais). O YOLO26n-cls acertou 8 das 10 fotos do teste.

Nesta entrega o problema passa a ser de detecção: o modelo localiza cada carro com uma caixa, e a contagem sai do
número de caixas. A classe de ocupação continua disponível, com os mesmos limites, mas agora como consequência da
contagem. A detecção dá um número em vez de uma faixa e deixa os erros visíveis: dá para ver quais carros o modelo
perdeu e o que ele confundiu com carro.

## 2. Dataset

### 2.1 Aquisição e anotação

As fotos foram tiradas com celulares, em 10 dias entre 07/09 e 27/11/2026, de pontos diferentes ao redor do pátio,
com resoluções de 1280×720 a 4032×3024. As caixas foram anotadas no CVAT e convertidas para o formato da YOLO.
Além das fotos reais, o dataset tem 36 imagens sintéticas, criadas para ter exemplos com menos carros: 25 feitas
apagando carros de fotos reais com inpainting (LaMa) e 11 editadas por IA. A foto de origem de cada imagem de IA foi
identificada por correspondência de pontos SIFT (250 ou mais pontos em comum com RANSAC); 5 tiveram a origem
encontrada e 6 não.

### 2.2 Alterações desde a entrega do dataset

Na entrega do dataset havia 28 imagens anotadas, com 1.097 caixas. Hoje são 80 imagens anotadas, 44 fotos reais e
36 sintéticas, e o dataset de detecção passou pelas mudanças abaixo:

- **Uma classe só, `carro`.** As 30 caixas de moto saíram: são poucas, e as das fotos reais são de só dois dias (09/09
  e 15/09), então não haveria como treinar e avaliar essa classe com imagens independentes. As classes `suv_picape` e
  `vaga_livre`, criadas no CVAT, não chegaram a ser usadas.
- **Duas fotos excluídas** por anotação errada: uma com o pátio cheio e nenhuma caixa (08.04.24) e outra com cerca de
  10 carros sem caixa (08.33.12).
- **Caixas corrigidas:** 14 caixas duplicadas (13 delas numa mesma imagem de inpainting) e uma caixa de 1×2 px criada
  por clique acidental foram apagadas. O script que monta o dataset também descarta duplicatas (IoU acima de 0,9 com
  outra caixa da mesma foto) e caixas com lado menor que 4 px, para o caso de uma nova exportação do CVAT.
- **Regra de anotação e revisão.** Conta todo carro **estacionado** no pátio, incluindo a borda direita, perto do muro
  e do contêiner; carros na rua e carros circulando pelo pátio não contam. Com essa regra, as anotações foram revisadas:
  um primeiro modelo rodou em todas as fotos e cada discordância com a anotação foi conferida na imagem. Saíram dessa
  revisão 13 motos que estavam marcadas como carro (em duas fotos, uma da validação e uma do treino), que passaram para
  a classe `moto`, e 53 caixas novas de carros estacionados que não tinham sido anotados: 48 em 19 fotos reais, quase
  todos na borda direita, e 5 em duas imagens de inpainting em que o carro não chegou a ser apagado.

### 2.3 Caracterização e divisão

| Conjunto | Dias | Fotos reais | Sintéticas | Carros (reais) | % dos carros | Carros por foto: média (mín. a máx.) | Ocupação: baixa / meio / alta |
|---|---|---|---|---|---|---|---|
| Treino | 09/09, 15/09 | 21 | 29 | 812 | 50,0% | 38,7 (14 a 55) | 1 / 10 / 10 |
| Validação | 09/10, 20/10, 27/11 | 13 | 0 | 326 | 20,1% | 25,1 (4 a 53) | 8 / 0 / 5 |
| Teste | 07/09, 08/10, 14/10, 25/11, 26/11 | 10 | 0 | 486 | 29,9% | 48,6 (39 a 58) | 0 / 0 / 10 |
| Total | 10 dias | 44 | 29 | 1.624 | | | |

A divisão foi feita **por dia**. Na classificação, fotos tiradas com menos de 20 s de diferença ficavam juntas; na
detecção isso não basta, porque a unidade avaliada é o carro: o mesmo carro na mesma vaga, fotografado minutos depois,
é o mesmo objeto, e cairia no treino e no teste. Como 15/09 sozinho tem 20 das 44 fotos reais e quase metade dos
carros, o script testou todas as 3¹⁰ formas de distribuir os 10 dias e ficou com a mais próxima de 50/20/30, contando
carros (as
métricas da detecção são por caixa). Validação e teste têm só fotos reais. Cada imagem sintética entra no treino
apenas se a sua foto de origem também está no treino; por isso 29 entram e 7 ficam de fora. As 6 imagens de IA sem
origem identificada entram no treino, como na classificação.

O que a tabela mostra e que pesa na avaliação:

- **O treino vem quase todo de um único dia**: 20 das 21 fotos reais são de uma manhã de 15/09 (entre 08:04 e
  08:28), e a outra é de 09/09. Validação e teste têm outros dias, outra luz e outras câmeras. O teste mede, portanto,
  se o modelo funciona em dias que ele não viu, mas o treino tem pouca variedade.
- **Os carros são pequenos.** Com a foto reduzida para 640 px, o lado mediano de uma caixa (raiz da área) fica entre
  21 e 30 px, e de 59% a 73% das caixas têm menos de 32 px (a faixa de "objetos pequenos" do COCO). Validação e teste
  têm muito mais carros minúsculos que o treino: 10% e 20% das caixas têm menos de 16 px, contra quase nenhuma no
  treino, provavelmente porque parte dessas fotos foi tirada de mais longe ou com enquadramento mais aberto. Isso
  motivou os experimentos com imagens maiores.
- **O teste é todo de alta ocupação.** As fotos com poucos carros (27/11) caíram na validação, que tem 8 fotos de
  ocupação baixa. No teste, a classe de ocupação não discrimina nada: responder sempre "alta" acerta as 10 fotos. Por
  isso a contagem é avaliada pelo erro em número de carros, comparado a uma referência simples (seção 6).

## 3. Pré-processamento e aumento de dados

- **Rótulos:** uma classe, sem duplicatas nem caixas degeneradas (seção 2.2).
- **Redimensionamento:** a YOLO reduz cada foto para o tamanho de entrada (640 px no lado maior na configuração base)
  mantendo a proporção.
- **CLAHE** (equalização adaptativa de histograma no canal L do espaço LAB, `clipLimit` 2 e blocos 8×8, como na aula de
  pré-processamento) foi avaliado como experimento, aplicado igualmente a treino, validação e teste. A motivação é a
  variação de luz entre os dias (sol forte com sombras marcadas e céu encoberto).
- **Aumento de dados:** os padrões da YOLO (mosaico com probabilidade 1, desligado nas últimas 10 épocas; espelhamento
  horizontal 0,5; escala ±0,5; translação ±0,1; variação de matiz 0,015, saturação 0,7 e brilho 0,4). Dois
  experimentos mexem nisso: rotação de ±5° (as fotos são tiradas com o celular na mão e saem um pouco tortas) e
  treino sem mosaico (o mosaico reduz as imagens, e os carros já são pequenos).
- **Imagens sintéticas** funcionam como aumento de dados para a ocupação baixa. O experimento `so_reais` mede se elas
  ajudam.

## 4. Treinamento

A configuração base é a do manual de detecção: YOLO26n pré-treinado no COCO (transferência de aprendizado), 640 px,
até 100 épocas com parada antecipada após 20 épocas sem melhora, batch 16, `deterministic=True`. O otimizador é fixo:
SGD com taxa de aprendizado inicial 0,01. Com `optimizer=auto` e tão poucas iterações (50 imagens de treino), a YOLO
escolheria AdamW com taxa 0,002, e numa primeira rodada da busca dois treinos com essa escolha divergiram (a perda de
validação virou NaN e o melhor peso ficou na 1ª época). O peso usado em cada treino é o `best.pt`, a época com o maior mAP50-95 na validação. Os treinos rodaram em
**[RESULTADO: máquina e GPU, de `metricas_val.json`]** com a Ultralytics **[RESULTADO: versão]**.

## 5. Busca de hiperparâmetros

Seguimos o protocolo da aula de pré-processamento: cada experimento muda uma coisa em relação à base e mantém a mesma
divisão, as mesmas sementes e o mesmo número de épocas. A comparação é feita na validação, e o teste fica de fora de
todas as escolhas.

| Experimento | O que muda | Por quê |
|---|---|---|
| `base` | nada (configuração do manual) | referência |
| `img960`, `img1280` | imagem de entrada com 960 e 1280 px (batch 8) | carros pequenos |
| `modelo_s` | YOLO26s no lugar do YOLO26n | mais capacidade |
| `rot5` | rotação de ±5° no aumento de dados | fotos tortas |
| `sem_mosaico` | mosaico desligado | o mosaico encolhe os carros |
| `clahe` | CLAHE em todas as imagens | variação de luz |
| `so_reais` | treino sem as imagens sintéticas | as sintéticas ajudam? |

Com 50 imagens de treino, duas execuções iguais com sementes diferentes já dão notas diferentes. Por isso cada
experimento foi treinado com 3 sementes (0, 1 e 2), e as notas são média e desvio-padrão. Uma mudança só conta como
melhora se a média superar a da base por mais que o maior desvio-padrão entre as sementes dos dois. Em cada dimensão
(tamanho da imagem, modelo, rotação, mosaico, pré-processamento, dados) fica a melhor mudança que passou nesse
critério. Se mais de uma dimensão tiver vencedora, elas são treinadas juntas no experimento `final`, também com 3
sementes. O modelo oficial é o experimento de maior mAP50-95 médio na validação (incluindo o `final`), na semente de
maior nota.

Um treino que diverge não mede a configuração, só mostra que o treino deu errado. Por isso um treino é marcado como
**falho** quando o melhor peso fica na 1ª época (o treino nunca melhorou), quando alguma métrica de validação vira NaN
ou quando a perda de validação termina em NaN. Ele aparece na tabela, mas fica fora da média, da decisão e da escolha
do modelo oficial. **[RESULTADO: dizer se algum treino falhou com o SGD.]**

**[RESULTADO: tabela de `resultados/busca.md` e gráfico `resultados/busca.png`. Comentar quais mudanças melhoraram, o
custo de cada uma em tempo de treino e, se houve `final`, se a combinação somou os ganhos.]**

**[RESULTADO: curvas de treino do modelo oficial (`resultados/busca/<oficial>/results.png`): o treino convergiu? A
perda de validação voltou a subir? Em que época ficou o `best.pt` e quando a parada antecipada interrompeu?]**

## 6. Avaliação no teste

O teste foi usado uma vez, depois de toda a busca, sem ajustes posteriores. O `best.pt` é o modelo oficial; o
`last.pt` foi avaliado só para comparação.

- **Detecção:** precisão (P), recall (R), F1 = 2PR/(P+R), mAP50 e mAP50-95 (a média do mAP nos limiares de IoU de 0,50
  a 0,95, a métrica principal), com a matriz de confusão (carro × fundo) e as curvas PR e F1 geradas pela YOLO
  (`model.val(split="test")`).
- **Contagem:** o número de carros previstos depende do limiar de confiança. O limiar que minimiza o erro de contagem
  foi escolhido na validação, entre 0,05 e 0,90, e depois aplicado ao teste. Em cada foto do teste, cada caixa
  prevista é casada com uma caixa real (IoU ≥ 0,5, da previsão mais confiante para a menos), o que separa acertos,
  falsos positivos e carros perdidos. Isso importa porque erros opostos se cancelam na contagem: uma foto pode ter a
  contagem quase certa com muitos carros perdidos e muitos falsos positivos.
- **Referência:** o erro de contagem do modelo é comparado ao de um chute fixo, a média de carros por foto real do
  treino (38,7). Um modelo útil precisa errar bem menos que esse chute.
- **Baseline x proposto:** a base da busca (YOLO26n a 640 px, na semente de maior nota na validação) também é avaliada
  no teste, com as mesmas métricas e o mesmo procedimento de contagem, para comparar o modelo de partida com o modelo
  proposto. Isso não muda nenhuma escolha: o baseline só é medido para a comparação.
- **Erros por tamanho do carro:** como há uma classe só, a pergunta "quais classes são mais difíceis" vira "quais
  carros são mais difíceis". O recall é separado pelo tamanho do carro (lado, a raiz da área, com a foto reduzida a
  640 px: menos de 16 px, de 16 a 32 px e 32 px ou mais), para os dois modelos.

**[RESULTADO: tabela baseline x proposto do `teste.md` e recall por tamanho: o ganho do modelo proposto vem dos carros
pequenos?]**

**[RESULTADO: tabela de `resultados/teste/teste.md` com best.pt e last.pt (época, mAP50-95 de validação e métricas
no teste) e a comparação validação × teste.]**

**[RESULTADO: contagem no teste: limiar escolhido, erro absoluto médio do modelo e da referência, tabela por foto.]**

**[RESULTADO: matriz de confusão normalizada (`teste/graficos_best/`), exemplos da galeria (`teste/galeria/`) e
análise de pelo menos um falso positivo de alta confiança (`teste/erros/`).]**

## 7. Limitações

O que já se sabe antes do treino:

- **Pouco dado e pouca variedade.** São 44 fotos reais de 10 dias, e o treino é quase todo de uma manhã só. O teste
  tem 10 fotos de 5 dias. Por carro (486 no teste) as métricas são mais estáveis que por foto, mas a conclusão sobre
  dias novos se apoia em 5 dias.
- **Carros que não contam.** Pela regra de anotação, carros na rua e carros circulando pelo pátio não têm caixa. O
  modelo não sabe onde o pátio termina nem se o carro está parado, então tende a detectá-los: no teste eles contam
  como falsos positivos. Como as fotos são tiradas na mão, de pontos diferentes, não há uma máscara fixa da área do
  pátio que resolva isso (o `grid.json` tem essa área para uma foto de referência só).
- **Anotação ainda imperfeita.** A revisão usou um modelo para achar os carros sem caixa, e esse modelo tinha
  aprendido a ignorar a borda direita do pátio, onde faltavam caixas no treino; pode haver carros nessa área que a
  revisão não pegou. Em algumas fotos, as caixas da fileira da frente continuam maiores que os carros e se sobrepõem.
  Com o critério IoU ≥ 0,5, uma previsão bem posicionada pode virar falso positivo e carro perdido ao mesmo tempo, e
  o mAP50-95 penaliza ainda mais.
- **Ocupação no teste.** Como o teste é todo de alta ocupação, ele não verifica os limites entre as classes.
- **Classe única.** Motos ficam de fora, e caminhonetes contam como carro.
- **Imagens sintéticas** podem ter artefatos do inpainting: em algumas, o carro apagado deixou uma mancha escura com
  o formato de um carro. O experimento `so_reais` mostra se elas ajudam ou atrapalham.

**[RESULTADO: conclusão crítica. O modelo é satisfatório para contar carros? Quais erros dominam (carros pequenos,
oclusão, carros fora do pátio)? O que melhoraria: mais dias no treino, anotação revisada, máscara do pátio?]**

## 8. Reprodutibilidade

O dataset de detecção é gerado de forma determinística a partir de `dados/anotacoes/` por `deteccao/scripts/1_preparar_dataset.py`.
A busca, o resumo e o teste são feitos por `2_treinar.py`, `3_resumir_busca.py` e `4_avaliar_teste.py`, com sementes fixas.
As regras de divisão, limpeza e decisão são cobertas por testes automáticos (`python -m unittest discover -s
deteccao/scripts`), que incluem um treino curto de ponta a ponta. Métricas, tabelas, gráficos e o modelo final ficam em
`deteccao/resultados/`.
