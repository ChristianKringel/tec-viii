Busca de hiperparâmetros: cada experimento muda uma coisa em relação à base. Comparação com 3 sementes (0, 1, 2) por experimento. Notas do best.pt na validação; o teste não participa de nenhuma escolha. Ruído = maior desvio-padrão entre as sementes da base e do experimento.

| Experimento | O que muda | mAP50-95 val (média ± dp) | Diferença p/ base | mAP50 val | F1 val | Época do best | Min por treino | Decisão |
|---|---|---|---|---|---|---|---|---|
| base | yolo26n, 640 px, 100 épocas, paciência 20, batch 16, SGD com lr0 0,01 | 0,722 ± 0,006 | — | 0,970 | 0,945 | 75 de 91 | 2,9 | referência |
| img960 | imgsz=960, batch=8 | 0,787 ± 0,003 | +0,065 | 0,977 | 0,960 | 70 de 86 | 4,2 | melhorou além do ruído, mas outro da mesma dimensão foi melhor |
| img1280 | imgsz=1280, batch=8 | 0,802 ± 0,004 | +0,080 | 0,977 | 0,961 | 65 de 85 | 35,8 | melhorou além do ruído: entra no final (**oficial**) |
| modelo_s | model=yolo26s.pt | 0,777 ± 0,003 | +0,055 | 0,981 | 0,971 | 87 de 100 | 10,9 | melhorou além do ruído: entra no final |
| rot5 | degrees=5.0 | 0,689 ± 0,012 | -0,033 | 0,965 | 0,932 | 58 de 78 | 2,5 | não melhorou |
| sem_mosaico | mosaic=0.0 | 0,715 ± 0,002 | -0,007 | 0,964 | 0,925 | 84 de 97 | 3,0 | não melhorou |
| clahe | preproc=clahe | 0,720 ± 0,006 | -0,002 | 0,969 | 0,944 | 81 de 96 | 2,9 | não melhorou |
| so_reais | dados=reais | 0,702 ± 0,009 | -0,020 | 0,955 | 0,916 | 98 de 100 | 2,5 | não melhorou |
| final | model=yolo26s.pt, imgsz=1280, batch=8 | 0,821 ± 0,005 | +0,099 | 0,980 | 0,973 | 76 de 92 | 113,8 | incompleto: faltam sementes, fora da decisão |
