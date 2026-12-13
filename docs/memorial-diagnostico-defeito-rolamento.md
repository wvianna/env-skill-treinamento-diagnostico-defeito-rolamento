# PROJETO HPC — IDENTIFICAÇÃO DE FALHAS EM ROLAMENTOS POR ASSINATURAS ESPECTRAIS (FFT) UTILIZANDO INTELIGÊNCIA ARTIFICIAL

## 1. INSTRUÇÃO PRINCIPAL

Atue como um engenheiro de software, engenheiro de computação e pesquisador especializado em:

- Inteligência artificial.
- Aprendizado de máquina.
- Redes neurais convolucionais.
- Processamento digital de sinais.
- Análise espectral.
- Transformada Rápida de Fourier (FFT).
- Diagnóstico de falhas em máquinas rotativas.
- Manutenção preditiva.
- Computação de alto desempenho (HPC).
- PyTorch.
- CUDA.
- Spack.
- Slurm.
- Documentação científica e elaboração de materiais didáticos.

Sua tarefa é desenvolver, implementar, executar, avaliar e documentar integralmente um sistema de reconhecimento de falhas em rolamentos de motores elétricos utilizando exclusivamente assinaturas espectrais obtidas pela Transformada Rápida de Fourier (FFT).

O projeto utilizará o conjunto de dados público da Case Western Reserve University (CWRU), que disponibiliza medições experimentais de vibração de rolamentos em diferentes condições operacionais.

A infraestrutura de execução será o cluster HPC disponível, especialmente o nó equipado com duas GPUs NVIDIA A2.

**REQUISITO FUNDAMENTAL: TODA A ANÁLISE E CLASSIFICAÇÃO DOS DEFEITOS DEVERÁ SER REALIZADA NO DOMÍNIO DA FREQUÊNCIA.**

O modelo de inteligência artificial deverá receber como entrada os espectros de frequência, e não os sinais temporais.

Não utilizar características estatísticas do domínio do tempo para treinar os modelos.

Os sinais temporais originais deverão ser utilizados exclusivamente como fonte para a transformação FFT e para a preparação dos espectros.

O objetivo final é desenvolver uma aplicação que receba um arquivo de medição de vibração, calcule sua assinatura espectral e utilize o modelo treinado para identificar a condição do rolamento.

O projeto será utilizado como estudo de caso em uma palestra sobre análise espectral, inteligência artificial e computação de alto desempenho.

Não se limite à produção de códigos ou documentação conceitual. Execute as etapas possíveis, valide a infraestrutura, obtenha os dados, construa os espectros, treine os modelos, avalie os resultados, desenvolva a aplicação e produza a apresentação PowerPoint.

---

# 2. OBJETIVO DO PROJETO

Desenvolver um sistema de classificação supervisionada capaz de identificar quatro condições de rolamentos a partir de suas assinaturas espectrais.

| Classe | Identificação | Descrição |
|---|---|---|
| 0 | NORMAL | Rolamento em condição normal |
| 1 | INNER_RACE | Defeito na pista interna |
| 2 | OUTER_RACE | Defeito na pista externa |
| 3 | BALL | Defeito no elemento rolante |

O sistema deverá aprender a identificar diferenças entre os espectros associados às quatro condições.

O processo geral será:

1. Obter os sinais experimentais de vibração.
2. Identificar os canais e as frequências de aquisição.
3. Segmentar os sinais em janelas.
4. Aplicar a FFT em cada janela.
5. Gerar os espectros de amplitude.
6. Preparar os vetores espectrais.
7. Construir o conjunto de dados de treinamento.
8. Treinar modelos de aprendizado de máquina.
9. Treinar uma CNN 1D.
10. Avaliar os resultados.
11. Desenvolver uma aplicação de classificação.

O modelo deverá receber um vetor espectral e retornar a classe identificada.

Não utilizar o sinal temporal bruto diretamente como entrada da rede neural.

---

# 3. RESTRIÇÃO FUNDAMENTAL: ANÁLISE EXCLUSIVAMENTE NO DOMÍNIO DA FREQUÊNCIA

Esta seção estabelece uma restrição obrigatória para toda a implementação.

## 3.1 Dados utilizados no treinamento

Os dados de treinamento deverão ser constituídos por assinaturas espectrais.

Cada amostra deverá representar um espectro de amplitude, contendo os valores de amplitude associados às respectivas frequências.

Representação conceitual:

```text
Frequência (Hz)     Amplitude
--------------------------------
0                   0.0012
5.86                0.0021
11.72               0.0035
17.58               0.0082
23.44               0.0151
29.30               0.0321
...
```

A entrada do modelo será um vetor numérico:

```python
spectrum = [
    amplitude_0,
    amplitude_1,
    amplitude_2,
    amplitude_3,
    ...
]
```

A frequência correspondente a cada posição deverá ser conhecida e preservada nos metadados.

## 3.2 Operações permitidas

São permitidas operações necessárias à obtenção e preparação dos espectros:

- Leitura dos arquivos MATLAB.
- Identificação dos sinais de vibração.
- Segmentação dos sinais originais.
- Remoção de offset, quando justificada.
- Aplicação de janela de Hann ou outra janela tecnicamente justificada.
- Cálculo da FFT.
- Obtenção do espectro unilateral.
- Cálculo da magnitude espectral.
- Normalização dos espectros.
- Reamostragem, quando necessária.
- Filtragem espectral, somente quando tecnicamente justificada.
- Seleção de faixas de frequência.
- Preparação dos vetores espectrais.

Essas operações não autorizam a utilização de características temporais como entradas do classificador.

## 3.3 Operações proibidas como entrada do modelo

Não utilizar:

- RMS calculado no domínio do tempo.
- Kurtosis.
- Skewness.
- Variância temporal.
- Média temporal.
- Crest Factor.
- Shape Factor.
- Impulse Factor.
- Peak-to-peak temporal.
- Outras características estatísticas extraídas diretamente da forma de onda temporal.

Não implementar um classificador híbrido que utilize simultaneamente características temporais e espectrais.

Não utilizar o sinal bruto como segunda entrada da CNN.

**O modelo deverá aprender exclusivamente com a representação espectral.**

## 3.4 Análise exploratória

A visualização da forma de onda temporal poderá ser utilizada somente para inspeção da integridade dos dados de origem.

Entretanto, a análise técnica das diferenças entre condições de rolamento deverá ser baseada nos espectros de frequência.

Os gráficos apresentados na palestra deverão priorizar:

- Espectro de amplitude.
- Comparação entre assinaturas espectrais.
- Picos espectrais.
- Distribuição de energia por frequência.
- Regiões espectrais associadas aos defeitos.

---

# 4. INFRAESTRUTURA HPC

O ambiente de execução será o cluster HPC existente.

O nó GPU identificado preliminarmente é:

`pedro-alvares-cabral`

Esse nó possui duas GPUs NVIDIA A2, com 16 GB de VRAM cada.

Essas informações deverão ser verificadas.

Inspecionar:

- Sistema operacional.
- Kernel.
- Driver NVIDIA.
- CUDA.
- NCCL.
- PyTorch.
- CPUs.
- Memória RAM.
- Memória das GPUs.
- Partições Slurm.
- Configuração GRES.
- Disponibilidade de armazenamento.
- Políticas de utilização.

Executar, conforme disponibilidade:

```bash
sinfo
squeue
scontrol show node
nvidia-smi
nvcc --version
spack --version
spack find
```

Não presumir nomes de partições ou configurações administrativas.

Não utilizar sudo.

Não modificar configurações administrativas.

Todas as dependências deverão ser instaladas no ambiente de usuário.

---

# 5. UTILIZAÇÃO DAS SKILLS EXISTENTES

Antes de implementar o projeto, localizar e utilizar as skills existentes no workspace:

1. SDD — Specification Driven Development.
2. Spack — gerenciamento de ambientes HPC.
3. Slurm — gerenciamento de jobs.

Essas skills já existem e não deverão ser recriadas.

Ler suas instruções antes de executar as atividades correspondentes.

Utilizar o processo SDD para:

- Especificação.
- Planejamento.
- Implementação.
- Testes.
- Validação.
- Registro das decisões.

Respeitar os mecanismos de aprovação previstos na skill SDD.

Não duplicar procedimentos já documentados nas skills.

---

# 6. ORGANIZAÇÃO DO WORKSPACE

Antes de realizar alterações:

1. Identificar a raiz do workspace.
2. Verificar o estado do Git.
3. Identificar AGENTS.md ou agents.md.
4. Identificar handoff.md.
5. Identificar instruções de agentes.
6. Preservar arquivos existentes.
7. Ler somente os arquivos necessários.

Não realizar leitura indiscriminada do workspace.

Caso seja necessário criar um projeto independente, utilizar:

`hpc-bearing-spectral-diagnosis/`

Estrutura sugerida:

```text
hpc-bearing-spectral-diagnosis/
│
├── README.md
├── AGENTS.md
├── handoff.md
├── .gitignore
│
├── spack.yaml
├── spack.lock
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── cwru/
│   ├── interim/
│   ├── spectra/
│   ├── processed/
│   └── splits/
│
├── configs/
│   ├── dataset.yaml
│   ├── fft.yaml
│   ├── spectral_preprocessing.yaml
│   ├── classical_models.yaml
│   ├── cnn.yaml
│   └── experiment.yaml
│
├── src/
│   ├── data/
│   │   ├── download_cwru.py
│   │   ├── inspect_dataset.py
│   │   ├── load_mat.py
│   │   ├── segment_signals.py
│   │   ├── create_splits.py
│   │   └── build_spectral_dataset.py
│   │
│   ├── spectral/
│   │   ├── windowing.py
│   │   ├── fft.py
│   │   ├── amplitude_spectrum.py
│   │   ├── spectral_normalization.py
│   │   ├── frequency_selection.py
│   │   └── spectral_analysis.py
│   │
│   ├── models/
│   │   ├── classical.py
│   │   ├── cnn1d.py
│   │   └── predict.py
│   │
│   ├── training/
│   │   ├── train_classical.py
│   │   ├── train_cnn.py
│   │   ├── evaluate.py
│   │   └── benchmark.py
│   │
│   ├── visualization/
│   │   ├── plot_spectra.py
│   │   ├── plot_spectral_comparison.py
│   │   ├── plot_frequency_peaks.py
│   │   ├── plot_confusion_matrix.py
│   │   └── plot_training.py
│   │
│   ├── application/
│   │   ├── inference.py
│   │   └── app.py
│   │
│   └── utils/
│       ├── reproducibility.py
│       └── metrics.py
│
├── jobs/
│   ├── test_gpu.sbatch
│   ├── train_cpu.sbatch
│   ├── train_1gpu.sbatch
│   ├── train_2gpu.sbatch
│   └── evaluate.sbatch
│
├── models/
│   ├── classical/
│   ├── cnn/
│   └── metadata/
│
├── results/
│   ├── metrics/
│   ├── spectra/
│   ├── plots/
│   ├── confusion_matrices/
│   ├── benchmarks/
│   └── reports/
│
├── logs/
│
├── docs/
│   ├── especificacao.md
│   ├── arquitetura.md
│   ├── infraestrutura_hpc.md
│   ├── conjunto_dados.md
│   ├── fundamentos_fft.md
│   ├── processamento_espectral.md
│   ├── assinaturas_espectrais.md
│   ├── preparacao_dataset.md
│   ├── arquitetura_cnn.md
│   ├── treinamento.md
│   ├── treinamento_distribuido.md
│   ├── avaliacao.md
│   ├── aplicacao.md
│   ├── limitacoes.md
│   ├── troubleshooting.md
│   └── reproducibilidade.md
│
├── tests/
│   ├── test_dataset.py
│   ├── test_fft.py
│   ├── test_spectra.py
│   ├── test_spectral_normalization.py
│   ├── test_model.py
│   ├── test_training.py
│   └── test_inference.py
│
└── presentation/
    ├── apresentacao_hpc_espectros.pptx
    ├── apresentacao_hpc_espectros.pdf
    ├── roteiro_apresentador.md
    └── assets/
```

Adaptar a estrutura se necessário, preservando a separação entre dados, processamento espectral, modelos, resultados e documentação.

---

# 7. FASE 1 — OBTENÇÃO DO CONJUNTO CWRU

Utilizar prioritariamente o conjunto de dados oficial da Case Western Reserve University.

Fonte:

https://engineering.case.edu/bearingdatacenter/welcome

Download:

https://engineering.case.edu/bearingdatacenter/download-data-file

Utilizar inicialmente os dados de 12 kHz do sensor Drive End (DE).

Selecionar quatro condições:

- Normal.
- Defeito na pista interna.
- Defeito na pista externa.
- Defeito no elemento rolante.

Considerar diferentes diâmetros de defeitos e cargas.

Agrupar inicialmente os diâmetros dentro das quatro classes principais.

Preservar os metadados originais.

Não misturar indiscriminadamente arquivos de 12 kHz e 48 kHz.

Verificar a frequência de aquisição de cada arquivo.

Caso seja necessário harmonizar frequências, documentar a reamostragem e utilizar filtragem antialias adequada.

Utilizar inicialmente somente o canal DE.

## 7.1 Download

Criar:

`src/data/download_cwru.py`

O script deverá:

- Obter os dados da fonte oficial.
- Registrar a origem dos arquivos.
- Evitar downloads duplicados.
- Verificar integridade.
- Registrar metadados.
- Gerar manifesto.
- Preservar os arquivos originais.

Armazenar em:

`data/raw/cwru/`

Não baixar indiscriminadamente todo o conjunto.

Começar com um subconjunto representativo das quatro classes.

## 7.2 Manifesto

Criar:

`data/raw/cwru/dataset_manifest.csv`

Campos:

- Arquivo.
- Origem.
- Classe.
- Diâmetro do defeito.
- Carga.
- RPM.
- Frequência de amostragem.
- Canal.
- Hash.
- Tamanho.

Documentar em:

`docs/conjunto_dados.md`

---

# 8. FASE 2 — INSPEÇÃO DOS DADOS

Criar:

`src/data/inspect_dataset.py`

Inspecionar os arquivos MATLAB.

Utilizar SciPy para arquivos MAT convencionais e h5py quando necessário para MAT 7.3.

Identificar:

- Variáveis.
- Canais.
- Frequência de amostragem.
- RPM.
- Comprimento dos sinais.
- Condição experimental.

Não presumir nomes idênticos de variáveis em todos os arquivos.

Gerar relatório de inspeção.

Verificar se existem condições experimentais diferentes entre as classes.

---

# 9. FASE 3 — SEGMENTAÇÃO DOS SINAIS

Antes de calcular a FFT, dividir cada aquisição em janelas.

A segmentação será utilizada exclusivamente para gerar amostras espectrais independentes.

Configuração inicial:

| Parâmetro | Valor |
|---|---:|
| Frequência de amostragem | 12 kHz |
| Tamanho da janela | 4096 amostras |
| Sobreposição | 50% |
| Duração | Aproximadamente 0,341 s |
| Resolução FFT | Aproximadamente 2,93 Hz |

A configuração deverá ser parametrizável.

Avaliar também janelas de 2048 e 8192 amostras, quando os dados permitirem.

Documentar a influência do tamanho da janela sobre a resolução espectral.

Não utilizar janelas de comprimentos diferentes sem uma estratégia explícita de harmonização dos vetores de frequência.

Cada janela deverá preservar:

- Arquivo original.
- Classe.
- Carga.
- Diâmetro do defeito.
- RPM.
- Frequência de amostragem.
- Canal.
- Índice da janela.
- Identificação do grupo experimental.

**Importante:** a janela temporal é apenas uma etapa de preparação para a transformação FFT. O vetor temporal não será utilizado como entrada do modelo.

---

# 10. FASE 4 — TRANSFORMADA RÁPIDA DE FOURIER

Implementar o processamento espectral em:

- `src/spectral/windowing.py`
- `src/spectral/fft.py`
- `src/spectral/amplitude_spectrum.py`

Esta é a etapa central do projeto.

## 10.1 Aplicação da janela

Utilizar inicialmente a janela de Hann.

Justificar sua utilização para reduzir os efeitos de leakage espectral.

Documentar:

- Janela utilizada.
- Comprimento.
- Ganho coerente.
- Resolução espectral.
- Efeito do janelamento.

Não aplicar janelas de maneira inconsistente entre classes.

## 10.2 Cálculo da FFT

Utilizar inicialmente:

`numpy.fft.rfft`

ou implementação equivalente validada.

Para uma janela de N amostras, calcular:

\[
X[k] = \operatorname{FFT}(x[n]w[n])
\]

A frequência correspondente será:

\[
f_k = \frac{k f_s}{N}
\]

A resolução espectral será:

\[
\Delta f = \frac{f_s}{N}
\]

Onde:

- \(f_s\): frequência de amostragem.
- \(N\): quantidade de amostras.
- \(k\): índice da componente espectral.

## 10.3 Espectro unilateral

Calcular o espectro unilateral de amplitude.

Implementar corretamente a normalização pela quantidade de pontos e pelo ganho da janela.

Tratar adequadamente os componentes DC e Nyquist.

Documentar a diferença entre:

- FFT complexa.
- Magnitude.
- Amplitude espectral.
- Densidade espectral de potência.
- Espectro de potência.

Não confundir amplitude FFT com PSD.

O projeto utilizará inicialmente o espectro unilateral de amplitude como representação principal.

Avaliar opcionalmente o uso de log-amplitude:

\[
S_{\log}(f)=\log(1+\alpha |X(f)|)
\]

O parâmetro \(\alpha\) deverá ser documentado.

## 10.4 Verificação matemática

Criar testes com sinais sintéticos de frequências conhecidas.

Por exemplo:

- Senoide de 50 Hz.
- Senoide de 120 Hz.
- Combinação de frequências.
- Sinal com ruído.

Verificar se a FFT identifica corretamente os picos.

Testar também:

- Frequência de Nyquist.
- Resolução espectral.
- Normalização da amplitude.
- Tratamento de DC.
- Comprimento dos vetores.

## 10.5 Frequência de interesse

Preservar inicialmente todo o espectro unilateral disponível.

Depois, avaliar faixas de frequência relevantes para os rolamentos.

Não remover frequências sem justificativa.

Se houver seleção de bandas, registrar os critérios e comparar com o espectro completo.

---

# 11. FASE 5 — CONSTRUÇÃO DAS ASSINATURAS ESPECTRAIS

Criar:

`src/data/build_spectral_dataset.py`

Cada janela temporal deverá gerar um vetor espectral.

O conjunto final deverá possuir uma estrutura conceitual semelhante a:

```text
spectral_dataset/
    X_spectra.npy
    y_labels.npy
    frequencies.npy
    metadata.csv
    manifest.json
```

Onde:

- `X_spectra`: matriz de assinaturas espectrais.
- `y_labels`: classes.
- `frequencies`: eixo de frequências.
- `metadata`: informações de origem.
- `manifest`: configuração utilizada.

A matriz de espectros deverá possuir formato:

\[
X \in \mathbb{R}^{M \times F}
\]

Onde:

- M representa a quantidade de amostras espectrais.
- F representa a quantidade de componentes de frequência.

Cada linha deverá representar uma assinatura espectral.

Cada coluna deverá representar uma frequência fixa.

Todos os espectros utilizados em um mesmo experimento deverão ter o mesmo eixo de frequência.

## 11.1 Normalização espectral

Avaliar:

1. Amplitude absoluta.
2. Normalização pelo máximo de cada espectro.
3. Normalização global baseada no conjunto de treinamento.
4. Log-amplitude.

Não utilizar estatísticas do conjunto de teste para ajustar a normalização.

A normalização individual por máximo pode remover diferenças absolutas de amplitude importantes para o diagnóstico.

Por isso, não adotá-la automaticamente como padrão.

Executar experimentos comparativos quando possível.

Selecionar a representação mais adequada com base na validação.

Registrar todas as decisões.

## 11.2 Armazenamento

Salvar os espectros em formato eficiente.

Preferir NumPy, Parquet ou HDF5, conforme a necessidade.

Evitar manter simultaneamente várias cópias volumosas dos mesmos dados.

Documentar o formato e o procedimento para reconstruir os espectros a partir dos arquivos originais.

---

# 12. FASE 6 — ANÁLISE DAS ASSINATURAS ESPECTRAIS

Esta etapa deverá apresentar as diferenças espectrais entre os quatro estados.

Criar:

`src/spectral/spectral_analysis.py`

Gerar:

1. Espectro de um rolamento normal.
2. Espectro de defeito na pista interna.
3. Espectro de defeito na pista externa.
4. Espectro de defeito no elemento rolante.
5. Comparação dos quatro espectros.
6. Espectros médios por classe.
7. Distribuição de amplitude por faixa de frequência.
8. Comparação entre diferentes cargas.
9. Comparação entre diferentes diâmetros de defeito.

Os gráficos deverão apresentar:

- Frequência em Hz no eixo X.
- Amplitude espectral no eixo Y.
- Identificação da classe.
- Frequência de amostragem.
- Tamanho da janela.
- Resolução espectral.

## 12.1 Frequências características de rolamentos

Documentar:

- FTF.
- BPFO.
- BPFI.
- BSF.

Quando as dimensões geométricas dos rolamentos estiverem disponíveis, calcular as frequências características.

Utilizar:

- Número de elementos rolantes.
- Diâmetro dos elementos rolantes.
- Diâmetro primitivo.
- Ângulo de contato.
- Rotação.

Não inventar dimensões.

Não afirmar que um pico pertence a uma frequência característica sem fundamentação.

Quando possível, marcar as frequências características nos gráficos.

Explicar a diferença entre frequências teóricas e picos observados experimentalmente.

## 12.2 Objetivo didático

Demonstrar como diferentes defeitos podem produzir alterações nas assinaturas espectrais.

Não presumir que cada defeito será identificado por um único pico.

Explicar que o classificador poderá aprender combinações de padrões espectrais.

---

# 13. FASE 7 — DIVISÃO DOS DADOS

Criar:

`src/data/create_splits.py`

**Esta etapa é fundamental para evitar vazamento de dados.**

Não dividir aleatoriamente as janelas espectrais provenientes de uma mesma aquisição.

A divisão deverá ocorrer por arquivo original ou grupo experimental, antes da segmentação.

Utilizar métodos adequados do Scikit-learn, como:

- GroupShuffleSplit.
- StratifiedGroupKFold.
- Estratégia equivalente.

Utilizar inicialmente:

- 70% treinamento.
- 15% validação.
- 15% teste.

Ajustar se a quantidade de arquivos não permitir essa proporção de forma adequada.

Nenhum grupo de aquisição poderá aparecer simultaneamente nos conjuntos de treinamento e teste.

Manter as classes representadas, quando possível.

Criar um manifesto de divisão.

## 13.1 Teste de generalização

Quando houver dados suficientes, executar um experimento adicional:

Treinar com determinadas condições de carga e testar em uma carga não utilizada no treinamento.

Ou treinar com determinados diâmetros de defeito e testar com outro diâmetro.

O objetivo será avaliar se o modelo reconhece padrões espectrais em condições experimentais não vistas.

Documentar as limitações.

---

# 14. FASE 8 — MODELOS DE APRENDIZADO DE MÁQUINA

Implementar dois modelos tradicionais como referência.

**Todos deverão receber exclusivamente assinaturas espectrais.**

## 14.1 Random Forest

Utilizar Scikit-learn.

Entrada:

Vetor de amplitude espectral.

Saída:

Uma das quatro classes.

Avaliar:

- Quantidade de árvores.
- Profundidade.
- Balanceamento.
- Critérios de divisão.

Não utilizar características temporais.

## 14.2 SVM

Utilizar Support Vector Machine.

Entrada:

Vetor espectral.

Avaliar:

- Kernel RBF.
- Regularização.
- Gamma.
- Normalização.

Ajustar hiperparâmetros exclusivamente com treinamento e validação.

Não utilizar o teste para selecionar configurações.

## 14.3 Redução dimensional

Se necessário, avaliar:

- Seleção de bandas.
- PCA.
- Outras técnicas adequadas.

A redução dimensional deverá ser ajustada somente com o conjunto de treinamento.

Documentar a interpretação dos componentes.

Não aplicar redução dimensional indiscriminadamente.

---

# 15. FASE 9 — CNN 1D PARA ASSINATURAS ESPECTRAIS

Implementar uma rede neural convolucional unidimensional utilizando PyTorch.

A rede deverá ser treinada do zero.

Não utilizar pesos pré-treinados.

**A entrada da CNN será o vetor de amplitude espectral.**

Não utilizar o sinal temporal original.

## 15.1 Arquitetura inicial

Configuração de referência:

| Elemento | Configuração |
|---|---|
| Entrada | Vetor espectral |
| Comprimento | Quantidade de bins FFT selecionados |
| Conv1D 1 | 16 filtros |
| Conv1D 2 | 32 filtros |
| Conv1D 3 | 64 filtros |
| Ativação | ReLU |
| Redução | MaxPooling1D |
| Regularização | Dropout |
| Saída | 4 classes |
| Loss | CrossEntropyLoss |
| Otimizador | AdamW |

A arquitetura poderá ser ajustada conforme os resultados.

Utilizar BatchNorm1d quando apropriado.

Considerar Global Average Pooling.

Calcular o número de parâmetros treináveis.

## 15.2 O que a CNN deverá aprender

A CNN deverá identificar padrões como:

- Picos espectrais.
- Conjuntos de picos.
- Regiões de maior amplitude.
- Distribuições espectrais.
- Alterações de energia em determinadas bandas.
- Combinações locais de componentes de frequência.

A CNN não receberá informações explícitas sobre RMS, Kurtosis ou outras características temporais.

## 15.3 Documentação

Explicar:

- Convolução unidimensional aplicada ao espectro.
- Filtros.
- Kernel.
- Stride.
- Padding.
- Pooling.
- Função de ativação.
- Backpropagation.
- Otimizador.
- Função de perda.
- Classificação multiclasse.

Criar diagrama Mermaid da arquitetura.

## 15.4 Treinamento

Configuração inicial:

| Parâmetro | Referência |
|---|---|
| Batch size | 64 |
| Épocas | Até 50 |
| Learning rate | 0,001 |
| Otimizador | AdamW |
| Weight decay | Configurável |
| Early stopping | Patience 8 |
| Seed | Fixa |

Ajustar de acordo com o conjunto de dados.

Registrar:

- Loss.
- Accuracy.
- Macro F1.
- Tempo por época.
- Tempo total.
- Uso de GPU.
- VRAM.

Salvar checkpoints.

Implementar retomada do treinamento.

---

# 16. FASE 10 — UTILIZAÇÃO DAS DUAS GPUs NVIDIA A2

Primeiramente validar a utilização de uma GPU.

Executar:

```bash
nvidia-smi
```

E:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

Executar um teste de treinamento pequeno.

## 16.1 Uma GPU

Treinar a CNN utilizando uma A2.

Registrar:

- Tempo.
- Throughput.
- Utilização.
- VRAM.
- Loss.

## 16.2 Duas GPUs

Avaliar treinamento distribuído com PyTorch DistributedDataParallel.

Utilizar:

- Um processo por GPU.
- DistributedSampler.
- Sincronização dos gradientes.
- Salvamento de checkpoints pelo processo principal.
- torchrun.

Consultar:

https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html

Se o treinamento for pequeno demais para justificar DDP, registrar essa condição.

Como alternativa, executar experimentos independentes simultaneamente nas duas GPUs, sem confundi-los com treinamento distribuído.

## 16.3 Benchmark

Comparar:

| Métrica | 1 GPU | 2 GPUs |
|---|---|---|
| Tempo de treinamento | Medido | Medido |
| Amostras/segundo | Medido | Medido |
| VRAM | Medida | Medida |
| Utilização | Medida | Medida |
| Eficiência | Calculada | Calculada |

Documentar os resultados reais.

---

# 17. FASE 11 — JOBS SLURM

Utilizar a skill Slurm existente.

Criar:

- `test_gpu.sbatch`
- `train_cpu.sbatch`
- `train_1gpu.sbatch`
- `train_2gpu.sbatch`
- `evaluate.sbatch`

Cada job deverá:

- Solicitar recursos adequados.
- Ativar o ambiente Spack.
- Executar o experimento.
- Registrar parâmetros.
- Gerar logs.
- Preservar checkpoints.
- Tratar erros.

Não presumir configurações de GRES.

Validar previamente a partição e os recursos.

Documentar:

- Submissão.
- Consulta.
- Acompanhamento.
- Cancelamento.
- Recuperação de resultados.

---

# 18. FASE 12 — AVALIAÇÃO DOS MODELOS

Avaliar os modelos com assinaturas espectrais do conjunto de teste.

Calcular:

- Accuracy.
- Balanced Accuracy.
- Precision.
- Recall.
- F1-score.
- Macro F1.
- Matriz de confusão.

Apresentar métricas por classe.

Comparar:

1. Random Forest.
2. SVM.
3. CNN 1D.

Utilizar exatamente o mesmo protocolo de divisão dos dados.

## 18.1 Overfitting

Analisar:

- Loss de treinamento.
- Loss de validação.
- Curvas de aprendizagem.
- Diferença de desempenho.
- Resultados por grupo experimental.

Não selecionar o melhor modelo pelo conjunto de teste.

## 18.2 Interpretabilidade espectral

Avaliar métodos para compreender quais regiões do espectro contribuem para a classificação.

Considerar:

- Permutation Importance para modelos clássicos.
- Análise de sensibilidade por faixa espectral.
- Grad-CAM adaptado para CNN 1D, quando tecnicamente adequado.

Apresentar as regiões de frequência relevantes.

Não afirmar que uma região é causalmente responsável por determinado defeito apenas com base em importância estatística.

## 18.3 Confiança

A aplicação poderá apresentar pontuações de classificação.

Não tratar automaticamente a saída Softmax como probabilidade calibrada.

Se houver calibração, realizá-la utilizando dados de validação.

Documentar as limitações.

---

# 19. FASE 13 — APLICAÇÃO FINAL

Desenvolver uma interface web com Gradio.

Arquivo:

`src/application/app.py`

A aplicação deverá receber um arquivo de vibração, calcular a FFT e realizar a classificação.

## 19.1 Entrada

Permitir:

- MAT.
- CSV.
- NPY.

Para CSV e NPY, permitir informar a frequência de amostragem.

Identificar o canal adequado nos arquivos MAT.

Informar o tamanho de janela utilizado.

A aplicação deverá executar exatamente o mesmo pipeline espectral do treinamento.

## 19.2 Processamento

O fluxo deverá ser:

```mermaid
flowchart TD
    A["Upload da medição"] --> B["Identificação da frequência de amostragem"]
    B --> C["Seleção do canal"]
    C --> D["Segmentação"]
    D --> E["Aplicação da janela Hann"]
    E --> F["Cálculo da FFT"]
    F --> G["Espectro unilateral"]
    G --> H["Normalização espectral"]
    H --> I["Modelo treinado"]
    I --> J["Classificação"]
    J --> K["Resultado"]
```

Não realizar classificação diretamente a partir da forma de onda.

## 19.3 Resultado

Apresentar:

- Classe identificada.
- Pontuações por classe.
- Espectro do sinal analisado.
- Frequências dominantes.
- Regiões espectrais relevantes.
- Modelo utilizado.
- Configuração da FFT.

Exemplo ilustrativo:

```text
DIAGNÓSTICO ES