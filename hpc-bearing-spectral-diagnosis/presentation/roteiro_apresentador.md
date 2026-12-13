# Roteiro do apresentador

Cada bloco corresponde a um slide de `apresentacao_hpc_espectros.pptx`.
Tempo-alvo: 20 a 25 minutos.

## 1. Capa — Diagnóstico de rolamentos por assinaturas espectrais
Apresente-se, diga o objetivo em uma frase: "detectar qual parte do rolamento
falhou olhando apenas para o espectro de vibração".

## 2. O problema
Um rolamento que falha para a linha de produção. O sinal de vibração no tempo
parece ruído para quem olha; a assinatura do defeito aparece na frequência.
Diga a regra do projeto desde já: **o modelo nunca vê o sinal temporal**, só o
espectro. Nada de RMS, kurtosis ou crest factor — é a restrição que torna o
estudo interessante.

## 3. Do sinal ao espectro
Explique o pipeline em quatro passos: segmentar em janelas de 4096 amostras,
remover o offset, aplicar Hann (leakage) e calcular a FFT unilateral de
amplitude. Mostre a conta: fs = 12 kHz, N = 4096 → Δf = 2,93 Hz e 2049 bins.
Destaque a normalização por Σw: é o que faz o eixo sair em amplitude, e não em
"unidades arbitrárias".

## 4. Assinaturas espectrais por classe
Pergunte à plateia o que muda entre as curvas. As falhas concentram energia em
faixas mais altas (~2–4 kHz); o rolamento normal domina em baixa frequência.
Seja honesto: **não** afirmamos que um pico específico é BPFO ou BPFI, porque a
geometria do mancal não está publicada na fonte que usamos.

## 5. Conjunto de dados CWRU
40 arquivos, 4 cargas, 3 diâmetros de defeito por tipo de falha. 2913 janelas
de 2049 bins. Insista na divisão por arquivo: dividir janelas aleatoriamente
faria o modelo "reconhecer" o arquivo, não o defeito — vazamento de dados.

## 6. Modelos comparados
Dois clássicos como referência (RF, SVM) e a CNN 1D. Explique a CNN em uma
frase: convolução de 7 bins "vê" ~20 Hz de contexto, e o pooling empilha essas
evidências para bandas cada vez mais largas. 18.628 parâmetros, treinada do zero.

## 7. Resultados
CNN e RF praticamente empatados (0,9957 e 0,9936 de macro-F1); o SVM fica bem
atrás (0,66). Comente o porquê: um único γ sobre 2049 dimensões não separa
pista externa de elemento rolante, mas cortes por bin (RF) e filtros locais
(CNN) separam. Diga que o teste foi usado uma única vez, após escolher o modelo
pela validação.

## 8. Matriz de confusão
Aponte os poucos erros: 2 janelas de elemento rolante e 1 de pista interna. Uma
janela errada não derruba o diagnóstico do arquivo, porque a decisão final é a
média das janelas.

## 9. Treinamento e HPC
27,6 s em CPU para 21 épocas com early stopping. Depois mostre os jobs Slurm:
teste de GPU, treino em 1 GPU, treino com 2 GPUs em DDP. Explique o essencial do
DDP: um processo por GPU, `DistributedSampler`, gradientes sincronizados,
checkpoint só no rank 0 e a decisão de parada replicada para os dois processos.
Se as medições de GPU estiverem no `docs/resultados.md`, mostre os números
reais; se não estiverem, diga que ficaram pendentes — não estime.

## 10. Aplicação
Abra `http://localhost:7861`, envie um `.mat` do conjunto de teste e mostre o
resultado: classe, pontuações e espectro com os picos dominantes. Reforce que é
o mesmo pipeline do treino e que o softmax não é probabilidade calibrada.

## 11. Limitações
Feche com o que o experimento **não** prova: 40 arquivos, cargas compartilhadas
entre treino e teste, generalização por carga/diâmetro ainda não executada,
frequências características não identificadas por falta de geometria do mancal.
