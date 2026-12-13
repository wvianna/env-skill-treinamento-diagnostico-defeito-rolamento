# Conjunto de dados — CWRU 12 kHz, sensor Drive End

## Fonte
Case Western Reserve University, Bearing Data Center:
<https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data>
e <https://engineering.case.edu/bearingdatacenter/normal-baseline-data>.

Todos os arquivos são `X###_DE_time` (vibração do mancal Drive End) com `X###RPM`
no mesmo `.mat`. Frequência de aquisição 12 kHz. Somente o canal **DE** é usado.

## Subconjunto escolhido
40 arquivos = 3 blocos de defeito (3 diâmetros × 4 cargas) por classe de falha,
mais 4 cargas de operação normal. Cada arquivo é um grupo experimental.

| Classe | Blocos (0 HP → 3 HP) | Diâmetros |
|---|---|---|
| NORMAL | 97–100 | — |
| INNER_RACE | 105–108, 169–172, 209–212 | 0.007", 0.014", 0.021" |
| OUTER_RACE | 130–133, 197–200, 234–237 | 0.007", 0.014", 0.021" (posição 6:00) |
| BALL | 118–121, 185–188, 222–225 | 0.007", 0.014", 0.021" |

Cargas: 0/1/2/3 HP ↔ ~1797/1772/1750/1730 rpm (valores do site). A variável
`RPM` de cada arquivo foi comparada com a tabela: divergência de 1–4 rpm
(`results/reports/inspecao_dados.csv`), compatível com a velocidade medida ser
arredondada no site. A coluna `rpm_file` do manifesto é a do arquivo.
A tabela de mapeamento está em `src/data/cwru_catalog.py`; o download gera
`data/raw/cwru/dataset_manifest.csv` com origem, classe, diâmetro, carga, RPM,
frequência de amostragem, canal, MD5 e tamanho.

Não foram baixados arquivos FE/BA nem os conjuntos de 48 kHz: misturar taxas
exigiria reamostragem, o que foi evitado por decisão de escopo.

## Segmentação
Janela de 4096 amostras (0,341 s), sobreposição 50%, janela Hann,
resolução Δf = 12000/4096 = 2,93 Hz, 2049 bins (0 … 6000 Hz).
Arquivos de defeito têm ~10 s e geram 58 janelas; os arquivos normais têm
comprimentos diferentes (10 s, 20 s e 40 s) e geram 58 a 236 janelas — daí
NORMAL ter mais amostras (824) que as demais classes (~696).

## Prevenção de vazamento
A divisão é feita **por arquivo** (grupo experimental), nunca por janela:
`src/data/create_splits.py`. 4 grupos por classe → 2 treino / 1 validação /
1 teste por classe (total 26/7/7 grupos; NORMAL fica 2/1/1).
Nenhum arquivo aparece em mais de um conjunto; `data/splits/splits.json`
registra o mapa.
