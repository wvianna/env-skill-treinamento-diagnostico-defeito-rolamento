# Metodologia espectral (domínio da frequência apenas)

## Regra dura
A entrada de todo modelo é o vetor de amplitude do espectro unilateral.
Nenhuma estatística temporal (RMS, kurtosis, crest factor…) e nenhum sinal
bruto entram no classificador. O sinal temporal só existe para gerar a FFT.

## Pipeline (`src/spectral/fft.py`)

1. Segmentação: janela `N = 4096`, passo `N·(1 − overlap)` = 2048 (50 %).
2. Remoção de offset: subtração da média do segmento (`detrend="mean"`).
   Justificativa: o bin DC carrega o offset do sensor, não a condição do mancal.
3. Janela Hann (`scipy.signal.get_window(..., fftbins=True)`), aplicada a todas
   as classes do mesmo modo. Reduz leakage espectral às custas de alargar o
   lóbulo principal (resolução efetiva ~2 bins).
4. `rfft` → espectro unilateral de amplitude:

   $$X[k] = \frac{2\,|\mathrm{FFT}(x\,w)|}{\sum_n w[n]},\qquad
     f_k = \frac{k f_s}{N},\qquad \Delta f = \frac{f_s}{N} = 2{,}93\ \text{Hz}$$

   DC e Nyquist não são dobrados (divisão por 2 nas bordas).
   Isso é **amplitude** (unidade do sinal), não PSD: nenhuma divisão por
   largura de banda é feita.
5. Matriz `X ∈ R^{M×F}`, `F = 2049` bins (0 … 6000 Hz), eixo de frequência
   idêntico para todos os arquivos (verificado com `np.allclose`).

## Normalização
Padrão escolhido: **z-score global por bin**, média/desvio calculados
*somente* no conjunto de treino (`src/spectral/normalization.py`) e congelados
em `models/metadata/normalization.npz`.
Não se usa normalização por máximo de cada espectro: ela apaga diferenças de
amplitude absoluta que carregam informação de severidade do defeito.

## Validação matemática
`tests/test_spectral.py` verifica, com sinais sintéticos:
senoide de 1 kHz alinhada ao bin (amplitude recuperada com erro < 2 %),
dois tons (50 e 120 Hz), presença de Nyquist, resolução `fs/N`, remoção de DC
e formato/sobreposição da segmentação.

## Frequências características de rolamento
FTF, BPFO, BPFI e BSF não são marcadas nos gráficos: a página oficial consultada
não publica a geometria do mancal (número de esferas, diâmetros, ângulo de
contato). Sem esses dados, qualquer valor seria inventado. A análise fica no
nível da comparação entre assinaturas espectrais médias por classe.
