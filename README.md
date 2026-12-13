# Diagnóstico de falhas em rolamentos por espectros de vibração

Estudo de caso de **análise espectral + aprendizado profundo + HPC**, usado como
material de treinamento e palestra. A pergunta do projeto é simples:

> Olhando **apenas para o espectro de frequência** da vibração, é possível dizer
> qual parte do rolamento falhou — pista interna, pista externa ou elemento
> rolante — ou se ele está normal?

O escopo completo (13 fases) está no memorial
[`docs/memorial-diagnostico-defeito-rolamento.md`](docs/memorial-diagnostico-defeito-rolamento.md).
O código executável, os dados, os modelos, os resultados e a apresentação estão
em [`hpc-bearing-spectral-diagnosis/`](hpc-bearing-spectral-diagnosis/).

## A ideia em um diagrama

```mermaid
flowchart LR
    A["Sinal de vibração<br/>(domínio do tempo)"] -->|"segmentar + janela Hann"| B["4096 amostras"]
    B -->|"FFT"| C["Espectro unilateral<br/>2049 bins · 0 a 6000 Hz"]
    C -->|"normalizar"| D["Assinatura espectral"]
    D --> E{"Modelo"}
    E --> F["NORMAL"]
    E --> G["PISTA INTERNA"]
    E --> H["PISTA EXTERNA"]
    E --> I["ELEMENTO ROLANTE"]

    style C fill:#e8f0fe,stroke:#4285f4
    style D fill:#e8f0fe,stroke:#4285f4
```

O sinal temporal **nunca** entra no modelo: ele existe só para gerar o espectro.
Nada de RMS, kurtosis ou crest factor — é a restrição central do estudo.

## Por que a frequência

No tempo, os quatro estados parecem ruído muito parecido. Na frequência, cada
defeito deixa um padrão diferente de picos e bandas de energia:

![Espectro unilateral médio de cada classe](hpc-bearing-spectral-diagnosis/results/plots/espectros_medios_por_classe.png)

*Média dos espectros de cada condição — CWRU 12 kHz, acelerômetro Drive End,
janelas de 4096 amostras com janela de Hann (resolução de 2,93 Hz). O rolamento
normal concentra energia em baixa frequência; os defeitos elevam bandas acima de
~2 kHz, com perfis distintos entre si.*

## Pipeline, etapa por etapa

```mermaid
flowchart TD
    subgraph dados["1. Dados"]
        A["download_cwru.py<br/>40 arquivos .mat + manifesto MD5"] --> B["load_mat.py<br/>lê X###_DE_time"]
    end
    subgraph espectral["2. Espectro (a etapa central)"]
        C["segmentar 4096 amostras<br/>50% de sobreposição"] --> D["remover offset<br/>(média)"]
        D --> E["janela de Hann"]
        E --> F["rfft → amplitude<br/>2 · abs(FFT x·w) / Σw"]
        F --> G["X: 2913 × 2049"]
    end
    subgraph split["3. Divisão sem vazamento"]
        H["create_splits.py<br/>por ARQUIVO, não por janela"] --> I["26 treino · 7 val · 7 teste"]
    end
    subgraph modelos["4. Modelos"]
        J["Random Forest"] --> K["SVM RBF"]
        K --> L["CNN 1D (PyTorch)"]
    end
    subgraph avaliacao["5. Avaliação"]
        M["evaluate.py<br/>métricas + matriz de confusão"] --> N["benchmark.py<br/>1 GPU vs 2 GPUs"]
    end
    B --> C
    G --> H
    I --> J
    I --> L
    L --> M
    N --> O["app.py (Gradio)<br/>upload → diagnóstico"]
```

Por que a divisão é por **arquivo** e não por janela: janelas do mesmo arquivo
são quase idênticas. Se algumas fossem para o treino e outras para o teste, o
modelo aprenderia "reconhecer o arquivo" e as métricas seriam falsas. Grupos
experimentais inteiros ficam de um lado ou de outro:

```mermaid
flowchart LR
    subgraph g1["arquivo 105.mat (grupo)"]
        w1["janela 1"] --- w2["janela 2"] --- w3["..."]
    end
    subgraph g2["arquivo 106.mat (grupo)"]
        v1["janela 1"] --- v2["janela 2"]
    end
    g1 --> TREINO["treino"]
    g2 --> TESTE["teste"]
    style g1 fill:#e6f4ea
    style g2 fill:#fce8e6
```

## A CNN 1D

Convolução unidimensional aplicada ao vetor de amplitude — um filtro de 7 bins
"vê" cerca de 20 Hz de contexto, e o pooling empilha evidências para bandas cada
vez mais largas:

```mermaid
flowchart LR
    A["espectro<br/>1 × 2049"] --> B["Conv1d 16 · k=7<br/>BN + ReLU + MaxPool"]
    B --> C["Conv1d 32 · k=7<br/>BN + ReLU + MaxPool"]
    C --> D["Conv1d 64 · k=7<br/>BN + ReLU + MaxPool"]
    D --> E["Global Average Pool"]
    E --> F["Dropout 0,3<br/>Linear 64 → 4"]
    F --> G["logits"]
```

18 628 parâmetros treináveis, treinada do zero (sem pesos pré-treinados).
Detalhes em [`docs/arquitetura_cnn.md`](hpc-bearing-spectral-diagnosis/docs/arquitetura_cnn.md).

## Resultados

Conjunto de teste: 467 janelas de 7 arquivos que o modelo nunca viu.

| Modelo | Accuracy | Macro F1 |
|---|---:|---:|
| Random Forest (300 árvores) | 0,9936 | 0,9936 |
| SVM RBF (C=10, γ=scale) | 0,7473 | 0,6646 |
| CNN 1D — treinada em 1 GPU | 0,9914 | 0,9914 |
| CNN 1D — treinada em 2 GPUs (DDP) | 0,9893 | 0,9892 |

![Matriz de confusão da CNN treinada em 1 GPU](hpc-bearing-spectral-diagnosis/results/metrics/cm_cnn.png)

*Os 4 erros da CNN: 3 elementos rolantes classificados como pista externa e 1
como pista interna. Nenhuma janela de pista externa ou normal foi perdida.*

O SVM fica bem atrás por um motivo específico e medido: ele manda **100 % das
janelas de pista interna para pista externa** (117 de 117). Um único `γ` sobre
2 049 dimensões não separa essas duas classes; cortes por bin (RF) e filtros
locais (CNN) separam.

### 1 GPU vs 2 GPUs (medido, não estimado)

| Config | s/época | amostras/s | VRAM pico | Eficiência |
|---|---:|---:|---:|---:|
| 1 × A2 | 0,97 | 1 920,6 | 120,2 MB | — |
| 2 × A2 (DDP) | 0,83 | 4 513,3 | 120,7 MB | 0,461 |

O DDP entrega 2,3× de throughput, mas a tarefa é pequena (1 863 janelas de 2 049
bins, 18 628 parâmetros) e a sincronização de gradientes come a maior parte do
ganho. O resultado honesto é: **não valeria a pena em produção**; o exercício
serve para mostrar o mecanismo funcionando. Benchmark completo em
[`docs/resultados.md`](hpc-bearing-spectral-diagnosis/docs/resultados.md).

## Como o ambiente se monta (cluster sem internet no nó GPU)

```mermaid
flowchart TD
    subgraph login["Nó de login (com internet)"]
        S1["spack concretize + install<br/>python, numpy, scipy, sklearn,<br/>pandas, matplotlib, pyyaml"] --> S2["view do Spack"]
        S2 --> S3["venv enxerga o view<br/>via 00-spack-view.pth"]
        S3 --> S4["pip: torch CUDA,<br/>gradio, python-pptx"]
        S4 --> S5["tudo em /home<br/>(compartilhado)"]
    end
    subgraph gpu["Nó GPU pedro-alvares-cabral (sem internet)"]
        J1["sbatch train_1gpu / train_2gpu"]
        J2["apenas importa<br/>do /home"]
        J1 --> J2
    end
    S5 --> J2
```

As bibliotecas científicas vêm do Spack; só `torch`, `gradio` e `python-pptx`
vêm de wheel pip (não há build Spack viável). O venv é ligado ao view por
`.pth` em vez de `--system-site-packages`, para o pip não instalar uma segunda
`numpy` e quebrar o `pandas` do view.

## Como reproduzir

```bash
cd hpc-bearing-spectral-diagnosis
spack env activate .                       # view: python + stack científica
.venv/bin/python -m tests.test_spectral    # 5 checagens da FFT (sinais sintéticos)
.venv/bin/python -m src.data.download_cwru # 40 arquivos + manifesto
.venv/bin/python -m src.data.build_spectral_dataset
.venv/bin/python -m src.data.create_splits
sbatch jobs/train_1gpu.sbatch              # ou train_cpu / train_2gpu (DDP)
sbatch jobs/evaluate.sbatch
.venv/bin/python -m src.application.app    # http://localhost:7861
```

Detalhes de recursos, partições e logs: `docs/infraestrutura_hpc.md`.
Estado das etapas e pendências: `HANDOFF.md`.

## Aplicação

Interface Gradio: envie um `.mat`, `.csv` ou `.npy` e receba a classe, as
pontuações por condição e o espectro com os picos dominantes. O app repete
exatamente o pipeline do treino (segmentar → Hann → FFT → normalizar), e avisa
na tela que a saída softmax **não** é probabilidade calibrada.

Verificado com arquivos do conjunto de teste: 237.mat → pista externa,
100.mat → normal, 172.mat → pista interna, 188.mat → elemento rolante.

## Estrutura

```
docs/memorial-*.md              escopo completo (13 fases)
hpc-bearing-spectral-diagnosis/
├── spack.yaml, spack.lock      ambiente científico
├── configs/experiment.yaml     janela, split, hiperparâmetros
├── src/{data,spectral,models,training,application,visualization,utils}
├── jobs/*.sbatch               5 jobs Slurm (CPU, 1 GPU, 2 GPUs, teste, avaliação)
├── docs/                       dados, metodologia, CNN, HPC, resultados
├── presentation/               12 slides + roteiro do apresentador
└── tests/test_spectral.py      validação matemática da FFT
```

## Limitações

- 40 arquivos é um subconjunto do CWRU: não extrapole para o dataset completo.
- Todas as cargas de um mesmo bloco de defeito aparecem em treino e teste; o
  experimento "treinar em 3 cargas, testar na 4ª" ainda não foi executado.
- Frequências características (BPFO, BPFI, BSF) não são marcadas nos gráficos:
  a geometria do mancal não está publicada na fonte consultada e não foi
  inventada.
- O DDP foi executado em 2 GPUs do mesmo nó; escalonamento multi-nó não foi medido.

## Skills do repositório

- `.github/skills/sdd-software` — especificação e implementação.
- `.agents/skills/spack-hpc-environment` — ambientes Spack.
- `.agents/skills/slurm-job-assistant` — jobs Slurm.
- `.github/skills/{artigo-cientifico-latex, monografia-engenharia-latex, premium-frontend-ui}`
  e `.github/agents/` — apoio de documentação e revisão.
