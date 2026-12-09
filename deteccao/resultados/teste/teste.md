Modelo oficial: **final**, semente 1, escolhido pela maior média de mAP50-95 na validação. Teste: 10 fotos de dias que não aparecem no treino nem na validação, 493 carros anotados.

| Pesos | Época | mAP50-95 val | P teste | R teste | F1 teste | mAP50 teste | mAP50-95 teste |
|---|---|---|---|---|---|---|---|
| best.pt | 89 de 100 | 0,825 | 0,974 | 0,973 | 0,973 | 0,985 | 0,876 |
| last.pt | 100 de 100 | 0,822 | 0,973 | 0,980 | 0,976 | 0,986 | 0,872 |

Baseline (a base da busca) x proposto (o modelo oficial), no mesmo teste. O teste não participou de nenhuma escolha: o baseline só é avaliado para a comparação.

| Modelo | Configuração | Semente | mAP50-95 val | P teste | R teste | F1 teste | mAP50 teste | mAP50-95 teste | Erro de contagem (carros/foto) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (base) | yolo26n, 640 px | 0 | 0,728 | 0,942 | 0,926 | 0,934 | 0,968 | 0,731 | 3,9 |
| Proposto (final) | yolo26s, 1280 px | 1 | 0,825 | 0,974 | 0,973 | 0,973 | 0,985 | 0,876 | 2,6 |

Recall por tamanho do carro (lado = raiz da área, com a foto reduzida a 640 px no lado maior), no limiar de contagem de cada modelo:

| Tamanho do carro | Carros | Recall baseline | Recall proposto |
|---|---|---|---|
| < 16 px | 70 | 0,829 | 0,986 |
| 16 a 32 px | 284 | 0,937 | 0,951 |
| >= 32 px | 139 | 0,986 | 0,971 |

Contagem com o best.pt e limiar de confiança 0,65, escolhido na validação (erro absoluto médio de 0,8 carros por foto na validação; o padrão da YOLO é 0,25). Nesse limiar, no teste: precisão 0,973, recall 0,961.

| No teste | Modelo | Referência: sempre 39,0 carros (média do treino) |
|---|---|---|
| Erro absoluto médio (carros por foto) | 2,6 | 10,3 |
| Erro médio (negativo = contou menos) | -0,6 | -10,3 |
| Classe de ocupação certa | 100% | 100% |

| Foto | Reais | Previstos | Acertos | Falsos positivos | Perdidos | Ocupação real | Ocupação prevista |
|---|---|---|---|---|---|---|---|
| 2026-09-09_23-46-09.jpg | 55 | 55 | 54 | 1 | 1 | alta-ocupacao | alta-ocupacao |
| 2026-10-08_18-38-27.jpg | 51 | 54 | 51 | 3 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-08_18-38-33.jpg | 39 | 40 | 39 | 1 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-09_13-28-51.jpg | 49 | 49 | 49 | 0 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-09_14-49-26.jpg | 53 | 54 | 53 | 1 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-14_15-15-08.jpg | 50 | 39 | 38 | 1 | 12 | alta-ocupacao | alta-ocupacao |
| 2026-10-14_18-30-58.jpg | 46 | 51 | 45 | 6 | 1 | alta-ocupacao | alta-ocupacao |
| 2026-10-20_08-50-59.jpg | 50 | 48 | 48 | 0 | 2 | alta-ocupacao | alta-ocupacao |
| 2026-10-20_08-51-11.jpg | 48 | 46 | 46 | 0 | 2 | alta-ocupacao | alta-ocupacao |
| 2026-10-20_09-36-13.jpg | 52 | 51 | 51 | 0 | 1 | alta-ocupacao | alta-ocupacao |

Falsos positivos mais confiantes (recortes em erros/):

| Recorte | Foto | Confiança |
|---|---|---|
| fp_01_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,89 |
| fp_02_2026-10-08_18-38-27.jpg | 2026-10-08_18-38-27.jpg | 0,88 |
| fp_03_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,88 |
| fp_04_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,87 |
| fp_05_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,86 |
| fp_06_2026-10-08_18-38-27.jpg | 2026-10-08_18-38-27.jpg | 0,85 |
| fp_07_2026-10-08_18-38-33.jpg | 2026-10-08_18-38-33.jpg | 0,85 |
| fp_08_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,80 |
| fp_09_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,76 |
| fp_10_2026-10-14_15-15-08.jpg | 2026-10-14_15-15-08.jpg | 0,73 |
| fp_11_2026-10-08_18-38-27.jpg | 2026-10-08_18-38-27.jpg | 0,73 |
| fp_12_2026-10-09_14-49-26.jpg | 2026-10-09_14-49-26.jpg | 0,71 |
