Busca de hiperparâmetros: cada experimento muda uma coisa em relação à base. Comparação com 3 sementes (0, 1, 2) por experimento. Notas do best.pt na validação; o teste não participa de nenhuma escolha. Ruído = maior desvio-padrão entre as sementes da base e do experimento.

| Experimento | O que muda | mAP50-95 val (média ± dp) | Diferença p/ base | mAP50 val | F1 val | Época do best | Min por treino | Decisão |
|---|---|---|---|---|---|---|---|---|
| base | yolo26n, 640 px, 100 épocas, paciência 20, batch 16 | 0,756 ± 0,006 | — | 0,962 | 0,942 | 84 de 97 | 4,0 | referência |
| img960 | imgsz=960, batch=8 | 0,823 ± 0,005 | +0,067 | 0,978 | 0,961 | 54 de 74 | 4,6 | melhorou além do ruído, mas outro da mesma dimensão foi melhor |
| img1280 | imgsz=1280, batch=8 | 0,851 ± 0,007 | +0,095 | 0,978 | 0,965 | 79 de 95 | 40,4 | melhorou além do ruído: entra no final (**oficial**) |
| modelo_s | model=yolo26s.pt | 0,574 ± 0,348 | -0,182 | 0,741 | 0,749 | 62 de 74 | 8,9 | não melhorou |
| rot5 | degrees=5.0 | 0,724 ± 0,004 | -0,031 | 0,958 | 0,930 | 70 de 90 | 3,3 | não melhorou |
| sem_mosaico | mosaic=0.0 | 0,749 ± 0,005 | -0,006 | 0,948 | 0,913 | 87 de 98 | 3,5 | não melhorou |
| clahe | preproc=clahe | 0,762 ± 0,006 | +0,006 | 0,959 | 0,940 | 82 de 98 | 3,6 | melhorou além do ruído: entra no final |
| so_reais | dados=reais | 0,602 ± 0,220 | -0,154 | 0,817 | 0,778 | 64 de 74 | 2,2 | não melhorou |
| final | imgsz=1280, batch=8, preproc=clahe | 0,848 ± 0,005 | +0,092 | 0,978 | 0,962 | 91 de 100 | 48,8 | combinação: clahe + img1280 |
