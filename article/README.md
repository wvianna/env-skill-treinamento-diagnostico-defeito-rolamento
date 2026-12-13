# Artigo — diagnóstico de rolamentos por assinaturas espectrais

Artigo científico em LaTeX sobre classificação de falhas em rolamentos usando
apenas o espectro unilateral de amplitude, com comparação entre Random Forest,
SVM e CNN 1D em ambiente HPC.

## Estrutura

```
article/
├── main.tex            preâmbulo, resumo, inclusão das seções e bibliografia
├── references.bib      referências verificadas (Crossref)
├── sections/           introdução, fundamentação, métodos, resultados, discussão, conclusão, apêndice
├── figures/            figuras vetoriais geradas por scripts/make_figures.py
├── scripts/            geração das figuras a partir dos artefatos do projeto
└── build/article.pdf   PDF compilado (versionado no git)
```

## Compilar

```bash
cd article
latexmk -pdf -interaction=nonstopmode -jobname=article -outdir=build main.tex
```

O PDF sai em `build/article.pdf`. Artefatos auxiliares (`*.aux`, `*.bbl`,
`*.fls`, `*.log`, …) estão ignorados pelo `.gitignore` da raiz.

## Regenerar as figuras

```bash
cd hpc-bearing-spectral-diagnosis
.venv/bin/python ../article/scripts/make_figures.py
```

O script lê apenas artefatos versionados (`data/spectra`, `data/splits`,
`data/raw/cwru`, `models/`, `results/`) e grava PDFs vetoriais em
`article/figures/`. Ele também recomputa as matrizes de confusão a partir dos
modelos salvos e verifica que as acurácias reproduzem `results/metrics/evaluation.json`.

## Dados e limites

Os arquivos brutos do CWRU não são redistribuídos: use
`src.data.download_cwru` para obtê-los da fonte pública. Os resultados valem
para o subconjunto de 40 arquivos deste estudo; não generalize para outros
mancais ou cargas não vistas (ver Seção 5 do artigo).
