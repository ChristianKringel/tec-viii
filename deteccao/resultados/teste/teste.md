Modelo oficial: **img1280**, semente 0, escolhido pela maior média de mAP50-95 na validação. Teste: 10 fotos de dias que não aparecem no treino nem na validação, 477 carros anotados.

| Pesos | Época | mAP50-95 val | P teste | R teste | F1 teste | mAP50 teste | mAP50-95 teste |
|---|---|---|---|---|---|---|---|
| best.pt | 82 de 100 | 0,859 | 0,959 | 0,932 | 0,945 | 0,977 | 0,785 |
| last.pt | 100 de 100 | 0,848 | 0,972 | 0,933 | 0,952 | 0,977 | 0,779 |

Contagem com o best.pt e limiar de confiança 0,20, escolhido na validação (erro absoluto médio de 1,3 carros por foto na validação; o padrão da YOLO é 0,25). Nesse limiar, no teste: precisão 0,925, recall 0,962.

| No teste | Modelo | Referência: sempre 28,5 carros (média do treino) |
|---|---|---|
| Erro absoluto médio (carros por foto) | 3,3 | 19,2 |
| Erro médio (negativo = contou menos) | 1,9 | -19,2 |
| Classe de ocupação certa | 100% | 0% |

| Foto | Reais | Previstos | Acertos | Falsos positivos | Perdidos | Ocupação real | Ocupação prevista |
|---|---|---|---|---|---|---|---|
| 2026-09-07_14-17-04.jpg | 57 | 60 | 56 | 4 | 1 | alta-ocupacao | alta-ocupacao |
| 2026-09-07_14-17-04_2.jpg | 55 | 59 | 51 | 8 | 4 | alta-ocupacao | alta-ocupacao |
| 2026-09-07_15-13-08.jpg | 44 | 44 | 43 | 1 | 1 | alta-ocupacao | alta-ocupacao |
| 2026-09-07_15-13-08_1.jpg | 49 | 49 | 49 | 0 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-08_18-38-27.jpg | 51 | 51 | 49 | 2 | 2 | alta-ocupacao | alta-ocupacao |
| 2026-10-08_18-38-33.jpg | 39 | 40 | 39 | 1 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-10-14_15-15-08.jpg | 50 | 43 | 41 | 2 | 9 | alta-ocupacao | alta-ocupacao |
| 2026-10-14_18-30-58.jpg | 46 | 50 | 45 | 5 | 1 | alta-ocupacao | alta-ocupacao |
| 2026-11-25_08-26-03.jpg | 43 | 50 | 43 | 7 | 0 | alta-ocupacao | alta-ocupacao |
| 2026-11-26_11-19-52.jpg | 43 | 50 | 43 | 7 | 0 | alta-ocupacao | alta-ocupacao |

Falsos positivos mais confiantes (recortes em erros/):

| Recorte | Foto | Confiança |
|---|---|---|
| fp_01_2026-09-07_14-17-04_2.jpg | 2026-09-07_14-17-04_2.jpg | 0,87 |
| fp_02_2026-09-07_15-13-08.jpg | 2026-09-07_15-13-08.jpg | 0,80 |
| fp_03_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,79 |
| fp_04_2026-10-08_18-38-33.jpg | 2026-10-08_18-38-33.jpg | 0,77 |
| fp_05_2026-09-07_14-17-04_2.jpg | 2026-09-07_14-17-04_2.jpg | 0,73 |
| fp_06_2026-09-07_14-17-04_2.jpg | 2026-09-07_14-17-04_2.jpg | 0,69 |
| fp_07_2026-09-07_14-17-04_2.jpg | 2026-09-07_14-17-04_2.jpg | 0,68 |
| fp_08_2026-11-26_11-19-52.jpg | 2026-11-26_11-19-52.jpg | 0,65 |
| fp_09_2026-11-26_11-19-52.jpg | 2026-11-26_11-19-52.jpg | 0,65 |
| fp_10_2026-10-14_18-30-58.jpg | 2026-10-14_18-30-58.jpg | 0,62 |
| fp_11_2026-11-26_11-19-52.jpg | 2026-11-26_11-19-52.jpg | 0,61 |
| fp_12_2026-11-25_08-26-03.jpg | 2026-11-25_08-26-03.jpg | 0,60 |
