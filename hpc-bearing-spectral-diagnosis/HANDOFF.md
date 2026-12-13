# HANDOFF

## Objetivo
Implementar o memorial `docs/memorial-diagnostico-defeito-rolamento.md`:
classificação de falhas em rolamentos **exclusivamente por assinaturas
espectrais FFT** (CWRU 12 kHz, canal DE, 4 classes), com HPC, CNN 1D,
aplicação Gradio e documentação.

## Estado: pipeline completo executado no cluster (CPU e GPU)

| Fase | Situação |
|---|---|
| 1–2 Obtenção e inspeção dos dados | ✅ 40 arquivos + manifesto + relatório |
| 3 Segmentação (4096, 50 %, Hann) | ✅ |
| 4 FFT / espectro unilateral | ✅ 5 testes com sinais sintéticos passando |
| 5 Dataset espectral | ✅ 2 913 × 2 049, eixo único verificado |
| 6 Análise espectral | ✅ gráficos por classe |
| 7 Splits por arquivo | ✅ 26/7/7 grupos |
| 8 RF + SVM | ✅ treinados e avaliados |
| 9 CNN 1D | ✅ treinada em CPU e nas GPUs |
| 10 1 GPU / 2 GPUs (DDP) | ✅ jobs 27511 e 27512 concluídos, benchmark medido |
| 11 Jobs Slurm | ✅ 27506, 27509, 27511, 27512, 27513 — todos COMPLETED |
| 12 Avaliação | ✅ `results/metrics/evaluation.json` |
| 13 Aplicação Gradio | ✅ rodando em :7861, testada por API com as 4 classes |
| Apresentação PPTX | ✅ 12 slides + roteiro do apresentador |
| Ambiente Spack | ✅ `spack.yaml` + `spack.lock` (specs já instaladas, instalação offline) |

## Resultados (teste, 467 janelas)
RF 0,9936 acc / 0,9936 macro-F1 · SVM 0,7473 / 0,6646 ·
CNN 1 GPU 0,9914 / 0,9914 · CNN 2 GPUs 0,9893 / 0,9892.

Benchmark: 0,97 s/época (1 GPU) vs 0,83 s/época (2 GPUs), eficiência 0,461 —
tarefa pequena demais para justificar DDP.

## Decisões
- Ambiente em duas camadas: Spack (python/numpy/scipy/sklearn/pandas/matplotlib/
  pyyaml, todas já no store do usuário) + venv com `torch` CUDA, gradio e
  python-pptx. O view Spack entra no venv por `.pth`, não por
  `--system-site-packages`, para o pip não duplicar numpy e quebrar o pandas.
- Nó GPU sem internet: wheels baixadas no nó de login, ambiente em `/home`
  compartilhado; jobs apenas importam.
- `/usr/bin/time` não existe no nó GPU: tempo e VRAM medidos no Python.
- `gr.Plot(format="png")`: a PIL do view Spack não suporta WebP.
- Normalização z-score global por bin (ajustada só no treino), não por máximo.
- FTF/BPFO/BPFI/BSF não marcadas: geometria do mancal não publicada na fonte.

## Pendências
1. Generalização por carga/diâmetro não visto (treinar em 3 cargas, testar na 4ª).
2. `presentation/apresentacao_hpc_espectros.pdf` (exportar do PPTX).
3. Subset maior do CWRU, se o estudo for ampliado.

## Próxima ação
Executar o experimento de generalização por carga e exportar o PDF dos slides.

## Artigo científico (13/12/2026)

- `article/` — projeto LaTeX completo (main.tex, references.bib, sections/,
  figures/, scripts/make_figures.py), autor William da Silva Vianna.
- PDF compilado e versionado: `article/build/article.pdf` (15 páginas, 11
  figuras, 7 tabelas), compilado com `latexmk -jobname=article -outdir=build`.
- Figuras geradas por script a partir dos artefatos (`data/spectra`, `models`,
  `results`); as matrizes de confusão foram recomputadas e as acurácias
  conferidas contra `results/metrics/evaluation.json`.
- `.gitignore` da raiz ampliado com os artefatos LaTeX (aux, bbl, fls, log,
  synctex, nav, snm, vrb, idx/ind, etc.); o PDF final continua versionado.

