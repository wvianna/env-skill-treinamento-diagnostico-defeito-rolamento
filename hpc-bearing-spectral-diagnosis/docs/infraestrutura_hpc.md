# Infraestrutura HPC verificada

Medições feitas no cluster (13/12/2026), não presumidas:

```
$ sinfo -s
cpu*  up  infinite  1/1/0/2  bartolomeu-dias,vasco-da-gama
gpu   up  infinite  1/0/0/1  pedro-alvares-cabral

$ scontrol show node pedro-alvares-cabral
CPUTot=64  RealMemory=257113 MB  Gres=gpu:2  State=MIXED
```

- Nó GPU `pedro-alvares-cabral`: 2 × NVIDIA A2 de 16 GB (nome/memória
  confirmados no job, ver `logs/bear-test-gpu-*.out`), 64 CPUs, ~251 GB RAM.
- No nó de login `nvidia-smi` não funciona (sem driver) — a validação de GPU
  só pode ocorrer dentro de um job.
- Spack disponível (`/opt/software/spack`), inclui
  `py-torch/2.1.2` (CUDA 12.3) exposto como módulo.

## Ambiente Python escolhido

Duas camadas, porque o nó GPU não tem internet e compilar `py-torch` no store do
usuário não é viável:

1. **Spack** (`spack.yaml` + `spack.lock`): python 3.11.7, numpy 1.26.4,
   scipy 1.13.1, scikit-learn 1.5.2, pandas 2.2.3, matplotlib 3.8.4,
   pyyaml 6.0. Todas as specs já estavam no store do usuário
   (`/home/william.vianna/spack`), então `spack install` é no-op e funciona
   offline. O `spack concretize` só precisou acessar o repositório local.
2. **venv sobre o view Spack** (`.venv`): adiciona
   apenas as wheels sem build Spack viável — torch 2.5.1+cu121, gradio 6.x,
   python-pptx. Instalado **uma vez no nó de login**; o diretório fica em
   `/home` (compartilhado), então o nó GPU importa tudo sem rede.

```bash
spack env activate .
spack install                      # no-op: todas as specs ja instaladas
.spack-env/view/bin/python -m venv .venv
# o venv precisa enxergar o view; NAO use --system-site-packages, porque o pip
# instalaria uma segunda numpy e quebraria o pandas do view
echo "$PWD/.spack-env/view/lib/python3.11/site-packages" \
  > .venv/lib/python3.11/site-packages/00-spack-view.pth
.venv/bin/pip install -r requirements.txt
```

Verificação: `.venv/bin/python -c "import numpy,scipy,sklearn,torch"`
mostra numpy 1.26.4 / scipy 1.13.1 / scikit-learn 1.5.2 vindos do view Spack e
torch 2.5.1+cu121 do venv.

## Jobs

| Arquivo | Partição | Recursos |
|---|---|---|
| `jobs/test_gpu.sbatch` | gpu | 1 GPU, 4 CPU, 16 GB, 10 min |
| `jobs/train_cpu.sbatch` | cpu | 8 CPU, 32 GB, 2 h |
| `jobs/train_1gpu.sbatch` | gpu | 1 GPU, 8 CPU, 32 GB, 1 h |
| `jobs/train_2gpu.sbatch` | gpu | 2 GPU, 16 CPU, 64 GB, 1 h |
| `jobs/evaluate.sbatch` | cpu | 4 CPU, 16 GB, 30 min |

O nó GPU é compartilhado (estava MIXED, com 12 CPUs e 96 GB já alocados),
por isso os jobs não pedem o nó inteiro.

```bash
sbatch jobs/test_gpu.sbatch
squeue -u $USER
scontrol show job <id>
seff <id>                 # eficiência pós-conclusão
scancel <id>              # cancelamento
tail -f logs/<jobname>-<id>.out
```
