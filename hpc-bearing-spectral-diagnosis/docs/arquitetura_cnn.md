# Arquitetura da CNN 1D sobre espectros

`src/models/cnn1d.py`. A entrada é o vetor de amplitude espectral normalizado
(2049 bins), **não** o sinal temporal. Treino do zero, sem pesos pré-treinados.

```mermaid
flowchart TD
    A["Espectro normalizado<br/>1 × 2049"] --> B["Conv1d 1→16, k=7, pad=3<br/>BatchNorm + ReLU"]
    B --> C["MaxPool1d(2)<br/>16 × 1024"]
    C --> D["Conv1d 16→32, k=7, pad=3<br/>BatchNorm + ReLU"]
    D --> E["MaxPool1d(2)<br/>32 × 512"]
    E --> F["Conv1d 32→64, k=7, pad=3<br/>BatchNorm + ReLU"]
    F --> G["MaxPool1d(2)<br/>64 × 256"]
    G --> H["AdaptiveAvgPool1d(1)<br/>64 × 1"]
    H --> I["Flatten + Dropout(0.3)"]
    I --> J["Linear 64→4"]
    J --> K["logits → CrossEntropyLoss"]
```

| Hiperparâmetro | Valor |
|---|---|
| Kernel | 7 bins ≈ 20,5 Hz de contexto por filtro |
| Stride / padding | 1 / 3 (`same`) |
| Pooling | MaxPool 2 em cada bloco; Global Average Pooling na saída |
| BatchNorm | após cada convolução, antes da ReLU |
| Dropout | 0,3 antes da camada final |
| Parâmetros treináveis | ~13 mil (impresso no log de treino) |

## Por que essa topologia
Kernel de 7 bins cobre ~20 Hz, ordem de grandeza de um pico espectral estreito
de defeito (com a janela Hann, um tom ocupa ~3–4 bins). As convoluções 1D
aprendem combinações locais de bins — picos, pares de picos e degraus de
amplitude — e o pooling sucessivo agrega essas evidências para bandas cada vez
mais largas, equivalente a uma análise multirresolução do espectro.

## Treino (`src/training/train_cnn.py`)
Batch 64, AdamW (lr 1e-3, weight decay 1e-4), até 50 épocas, early stopping com
paciência 8 sobre macro-F1 de validação. O melhor estado é salvo em
`models/cnn/cnn.pt` com metadados (`n_bins`, `classes`, época, val F1).

Manifesto por época em `results/metrics/cnn_train_history.json`:
loss de treino, loss/accuracy/macro-F1 de validação, segundos por época e pico
de VRAM.

### 1 GPU / CPU
Sem `torchrun`, o script usa `cuda:0` se existir, senão CPU.

### 2 GPUs (DDP)
`torchrun --standalone --nproc_per_node=2 -m src.training.train_cnn`.
Um processo por GPU, `DistributedSampler` por época, gradientes sincronizados
pelo `DistributedDataParallel`, métricas de validação reduzidas com
`all_reduce(AVG)` (a decisão de early stopping é idêntica nos dois ranks via
`broadcast`) e checkpoint salvo apenas pelo rank 0.
