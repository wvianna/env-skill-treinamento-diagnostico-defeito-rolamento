# hpc-bearing-spectral-diagnosis

Diagnóstico de falhas em rolamentos por **assinaturas espectrais (FFT)** — CWRU
12 kHz, canal Drive End, 4 classes (normal, pista interna, pista externa,
elemento rolante). Toda a classificação ocorre no domínio da frequência: o
sinal temporal serve apenas para gerar o espectro.

Implementa o memorial em `../docs/memorial-diagnostico-defeito-rolamento.md`.

## Estrutura

```
configs/experiment.yaml     parâmetros únicos (janela, split, hiperparâmetros)
src/data/                   catálogo CWRU, download+manifesto, leitura MAT, splits, dataset espectral
src/spectral/               janelamento, FFT/amplitude unilateral, normalização
src/models/cnn1d.py         CNN 1D sobre o espectro
src/training/               treino clássico (RF, SVM), treino CNN (1 GPU/CPU/DDP), avaliação
src/application/            pipeline de inferência + app Gradio
src/visualization/          espectros médios por classe
jobs/                       sbatch: teste GPU, treino CPU/1 GPU/2 GPU, avaliação
docs/                       dados, infraestrutura, metodologia, resultados
tests/test_spectral.py      validação matemática da FFT com sinais sintéticos
```

## Execução (na ordem)

```bash
spack env activate .                                # view com python/scipy/sklearn/pandas/matplotlib
.spack-env/view/bin/python -m venv .venv            # venv limpo...
echo "$PWD/.spack-env/view/lib/python3.11/site-packages" \
  > .venv/lib/python3.11/site-packages/00-spack-view.pth   # ...que enxerga o view
.venv/bin/pip install -r requirements.txt           # torch CUDA + gradio + pptx

.venv/bin/python -m tests.test_spectral              # validação da FFT
.venv/bin/python -m src.data.download_cwru           # 40 arquivos + manifesto
.venv/bin/python -m src.data.inspect_dataset         # relatório de inspeção
.venv/bin/python -m src.data.build_spectral_dataset  # matriz de espectros
.venv/bin/python -m src.data.create_splits           # split por arquivo
sbatch jobs/train_cpu.sbatch                         # RF + SVM + CNN em CPU
sbatch jobs/train_1gpu.sbatch                        # CNN em 1 GPU
sbatch jobs/train_2gpu.sbatch                        # CNN em 2 GPUs (DDP)
sbatch --dependency=afterok:<id1>:<id2> jobs/evaluate.sbatch
.venv/bin/python -m src.training.benchmark           # tabela 1 GPU vs 2 GPUs
.venv/bin/python -m src.application.app              # http://localhost:7861
.venv/bin/python -m presentation.make_deck           # PPTX da palestra
```

O nó de GPU não tem internet: faça o download dos dados e o `pip install` no nó
de login (o `.venv` fica em `/home`, compartilhado) e submeta os jobs.

## Resultados

Teste (467 janelas, split por arquivo): RF 0,9936 · SVM 0,6646 · CNN 1 GPU
0,9914 · CNN 2 GPUs 0,9892 (macro-F1). Detalhes, benchmark de GPU e limitações
em `docs/resultados.md`; estado das etapas em `HANDOFF.md`.
