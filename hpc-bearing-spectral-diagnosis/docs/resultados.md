# Resultados (execução real no cluster, 13/12/2026)

Dados: 40 arquivos CWRU 12 kHz DE → 2 913 janelas espectrais de 2 049 bins.
Split por arquivo: 26 grupos treino / 7 validação / 7 teste → 467 janelas de
teste, nenhuma proveniente de arquivo visto no treino.

## Desempenho no conjunto de teste

Treino executado via Slurm (job 27511, 1 GPU; job 27512, 2 GPUs DDP; job 27509, CPU).
Avaliação no job 27513.

| Modelo | Accuracy | Balanced acc. | Macro F1 |
|---|---:|---:|---:|
| Random Forest (300 árvores) | 0,9936 | 0,9935 | 0,9936 |
| SVM RBF (C=10, γ=scale) | 0,7473 | 0,7478 | 0,6646 |
| CNN 1D — treinada em 1 GPU | 0,9914 | 0,9914 | 0,9914 |
| CNN 1D — treinada em 2 GPUs (DDP) | 0,9893 | 0,9892 | 0,9892 |

Artefatos: `results/metrics/evaluation.json`, `per_class_report.csv`,
`cm_rf.png`, `cm_svm.png`, `cm_cnn.png`, `cm_cnn_ddp2.png`.

A escolha do modelo usa macro-F1 de **validação**: 1 GPU atingiu 0,9935 na época 7
(early stopping na 15); DDP atingiu 0,9935 na época 10 (parada na 18). O conjunto
de teste foi avaliado uma única vez, depois da escolha.

## 1 GPU vs 2 GPUs (medido, `results/metrics/benchmark_gpu.csv`)

| Config | s/época | amostras/s | VRAM pico | tempo total | melhor val macro-F1 |
|---|---:|---:|---:|---:|---:|
| 1 GPU | 0,97 | 1 920,6 | 120,2 MB | 14,57 s | 0,9935 (época 7) |
| 2 GPUs DDP | 0,83 | 4 513,3 | 120,7 MB | 15,80 s | 0,9935 (época 10) |

Eficiência de escalonamento: 0,461 (tempo 1 GPU / tempo 2 GPU / 2). Ou seja,
**o problema é pequeno para justificar DDP**: 1 863 janelas de 2 049 bins e
18 628 parâmetros cabem folgadamente em uma A2. O DDP entrega 2,3× de throughput
por época, mas cada época dura menos de 1 s e a sincronização de gradientes
consome a maior parte do ganho. O resultado correto é registrar isso, não
"vender" o speed-up.

Verificação do ambiente no nó GPU (job 27506): 2 × NVIDIA A2 15 356 MiB,
driver 550.54.14, CUDA 12.1, NCCL 2.21.5, matmul em GPU OK.

## Por que o SVM ficou atrás
O padrão de erro é claro: o SVM manda **todas as 117 janelas de pista interna
para pista externa** (`INNER_RACE → OUTER_RACE`), acertando as outras três
classes. Um kernel RBF com um único γ sobre 2 049 dimensões colapsa essas duas
classes; RF (cortes por bin) e CNN (combinações locais de bins) as separam. O
SVM usa o mesmo escalonamento e o mesmo split — a diferença é do modelo, não do
protocolo.

## O que as assinaturas mostram
`results/plots/espectros_medios_por_classe.png` e `espectros_individuais.png`:
as três condições de defeito concentram energia em faixas acima de ~2 kHz, com
perfis distintos, enquanto o rolamento normal tem espectro dominantemente de
baixa frequência. Não há afirmação de que um pico específico seja a frequência
característica do defeito (ver limitação abaixo).

## Elemento de aplicação
`src/application/app.py` (Gradio, porta 7861) verificado com arquivos do
conjunto de teste — na carga de página (sem erros de console) e pela API do
próprio app, que executa o mesmo handler da interface:

| Arquivo | Classe real | Diagnóstico | Confiança média |
|---|---|---|---:|
| 237.mat | OUTER_RACE | pista externa | 0,882 |
| 100.mat | NORMAL | normal | 0,979 |
| 172.mat | INNER_RACE | pista interna | 0,754 |
| 188.mat | BALL | elemento rolante | 0,771 |

O gráfico do espectro é devolvido como PNG (a PIL do view Spack não tem
suporte a WebP, que é o formato padrão do componente `Plot`; por isso
`format="png"`).

Limite do teste de interface: o navegador usado na verificação roda na máquina
local, então não consegue enviar um arquivo que existe apenas no cluster. A
página foi carregada sem erros de console e o preenchimento/classificação foi
exercitado pela API do próprio app (mesmo handler da interface).

## GPU / Slurm
Executado: `test_gpu` (27506), `train_1gpu` (27507, reenviado como 27511),
`train_2gpu` (27508, reenviado como 27512), `train_cpu` (27509) e `evaluate`
(27510/27513). Todos concluíram com estado COMPLETED.
A primeira tentativa de 1 e 2 GPUs falhou porque o nó não tem `/usr/bin/time`;
os scripts passaram a medir tempo e VRAM dentro do Python.

## Limitações
- 40 arquivos é um subconjunto; os resultados não devem ser extrapolados para
  o CWRU completo nem para outros mancais.
- Split por arquivo controla vazamento de janelas, mas todas as cargas de um
  mesmo bloco de defeito aparecem em treino e teste. O teste de generalização
  "treinar em 3 cargas, testar na 4ª" não foi executado.
- Softmax do modelo não é calibrado; as confianças exibidas são relativas.
- Variação de RPM do arquivo vs tabela do site é de 1–4 rpm (medida em
  `results/reports/inspecao_dados.csv`), não altera o resultado.
- O DDP foi executado em 2 GPUs do mesmo nó (`--standalone`); não se mediu
  escalonamento multi-nó.
