Modelo oficial: **img1280**, semente 0, escolhido pela maior média de mAP50-95 na validação. Teste: 10 fotos de dias que não aparecem no treino nem na validação, 493 carros anotados.

| Pesos | Época | mAP50-95 val | P teste | R teste | F1 teste | mAP50 teste | mAP50-95 teste |
|---|---|---|---|---|---|---|---|
| best.pt | 62 de 82 | 0,806 | 0,959 | 0,972 | 0,965 | 0,982 | 0,851 |
| last.pt | 82 de 82 | 0,799 | 0,955 | 0,970 | 0,962 | 0,984 | 0,856 |

Baseline (a base da busca) x proposto (o modelo oficial), no mesmo teste. O teste não participou de nenhuma escolha: o baseline só é avaliado para a comparação.

| Modelo | Configuração | Semente | mAP50-95 val | P teste | R teste | F1 teste | mAP50 teste | mAP50-95 teste | Erro de contagem (carros/foto) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (base) | yolo26n, 640 px | 0 | 0,728 | 0,942 | 0,926 | 0,934 | 0,968 | 0,731 | 3,9 |
| Proposto (img1280) | yolo26n, 1280 px | 0 | 0,807 | 0,959 | 0,972 | 0,965 | 0,982 | 0,851 | 2,3 |

Recall por tamanho do carro (lado = raiz da área, com a foto reduzida a 640 px no lado maior), no limiar de contagem de cada modelo:

| Tamanho do carro | Carros | Recall baseline | Recall proposto |
|---|---|---|---|
| < 16 px | 70 | 0,829 | 0,943 |
| 16 a 32 px | 284 | 0,937 | 0,965 |
| >= 32 px | 139 | 0,986 | 0,986 |

Contagem com o best.pt e limiar de confiança 0,45, escolhido na validação (erro absoluto médio de 0,7 carros por foto na validação; o padrão da YOLO é 0,25). Nesse limiar, no teste: precisão 0,962, recall 0,968.

| No teste | Modelo | Referência: sempre 39,0 carros (média do treino) |
|---|---|---|
| Erro absoluto médio (carros por foto) | 2,3 | 10,3 |
| Erro médio (negativo = contou menos) | 0,3 | -10,3 |
| Classe de ocupação certa | 100% | 100% |

| Foto | Reais | Previstos | Acertos | Falsos positivos | Perdidos | Ocupação real | Ocupação prevista |
|---|---|---|---|---|---|---|---|
| 2026-09-09_23-46-09.jpg | 55 | 56 | 55 | 1 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-08_18-38-27.jpg | 51 | 54 | 51 | 3 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-08_18-38-33.jpg | 39 | 41 | 39 | 2 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-09_13-28-51.jpg | 49 | 49 | 49 | 0 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-09_14-49-26.jpg | 53 | 54 | 53 | 1 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-14_15-15-08.jpg | 50 | 44 | 41 | 3 | 9 | alta-ocupacao | alta-ocupacao |
| 2026-10-14_18-30-58.jpg | 46 | 52 | 45 | 7 | 1 | alta-ocupacao | alta-ocupacao |
| 2026-10-20_08-50-59.jpg | 50 | 49 | 49 | 0 | 1 | alta-ocupacao | alta-ocupacao |
| 2026-10-20_08-51-11.jpg | 48 | 48 | 46 | 2 | 2 | alta-ocupacao | alta-ocupacao |
| 2026-10-20_09-36-13.jpg | 52 | 49 | 49 | 0 | 3 | alta-ocupacao | alta-ocupacao |

Falsos positivos mais confiantes (recortes em erros/):

| Recorte | Foto | Confiança |
|---|---|---|
| fp_01_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,91 |
| fp_02_2026-10-09_14-49-26.jpg | 2026-10-09_14-49-26.jpg | 0,89 |
| fp_03_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,88 |
| fp_04_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,88 |
| fp_05_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,88 |
| fp_06_2026-10-08_18-38-27.jpg | 2026-10-08_18-38-27.jpg | 0,87 |
| fp_07_2026-10-08_18-38-33.jpg | 2026-10-08_18-38-33.jpg | 0,87 |
| fp_08_2026-10-20_08-51-11.jpg | 2026-10-20_08-51-11.jpg | 0,86 |
| fp_09_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,82 |
| fp_10_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,81 |
| fp_11_2026-09-09_23-46-09.jpg | 2026-09-09_23-46-09.jpg | 0,78 |
| fp_12_2026-10-08_18-38-27.jpg | 2026-10-08_18-38-27.jpg | 0,76 |
