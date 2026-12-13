"""Treino da CNN 1D sobre espectros.

Uso:
    python -m src.training.train_cnn                 # 1 GPU se houver, senao CPU
    torchrun --nproc_per_node=2 -m src.training.train_cnn   # DDP com 2 GPUs
Saida: models/cnn/cnn.pt (melhor val macro-F1), results/metrics/cnn_train_history.json
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from src.models.cnn1d import CNN1D, count_parameters
from src.utils.config import MODELS, RESULTS, load_config
from src.utils.data_io import save_normalization, standardized_splits


def setup_distributed():
    """Inicializa DDP quando lancado por torchrun; devolve (rank, world, local_rank)."""
    if "RANK" not in os.environ:
        return 0, 1, 0
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), local_rank


class SpectrumDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).unsqueeze(1)  # (N, 1, bins)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss, correct, total, preds, targets = 0.0, 0, 0, [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss += criterion(logits, yb).item() * len(yb)
        p = logits.argmax(1)
        correct += (p == yb).sum().item()
        total += len(yb)
        preds.append(p.cpu())
        targets.append(yb.cpu())
    return loss / total, correct / total, torch.cat(preds), torch.cat(targets)


def main():
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    rank, world, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    splits, mean, std, classes = standardized_splits()
    if is_main:
        save_normalization(mean, std, classes)
    Xtr, ytr = splits["train"]
    Xva, yva = splits["val"]

    train_ds = SpectrumDataset(Xtr, ytr)
    train_sampler = (
        torch.utils.data.DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True)
        if world > 1
        else None
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=cfg["cnn"]["batch_size"],
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=world > 1,
        num_workers=2,
    )
    val_loader = torch.utils.data.DataLoader(
        SpectrumDataset(Xva, yva), batch_size=256, shuffle=False, num_workers=2
    )

    model = CNN1D(n_bins=Xtr.shape[1], n_classes=len(classes), dropout=cfg["cnn"]["dropout"]).to(device)
    if is_main:
        print(f"parametros treinaveis: {count_parameters(model):,} | device={device} | world={world}")
    if world > 1:
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["cnn"]["lr"], weight_decay=cfg["cnn"]["weight_decay"]
    )
    ckpt_path = MODELS / "cnn" / ("cnn_ddp2.pt" if world > 1 else "cnn.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_f1, best_epoch, bad_epochs, history = -1.0, -1, 0, []
    t0 = time.time()
    for epoch in range(cfg["cnn"]["epochs"]):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        run_loss, seen, t_ep = 0.0, 0, time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(yb)
            seen += len(yb)
        torch.cuda.synchronize() if torch.cuda.is_available() else None

        # Validacao agregada entre ranks para log consistente
        val_loss, val_acc, preds, targets = evaluate(model, val_loader, criterion, device)
        stats = torch.tensor([val_loss, val_acc], device=device)
        if world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)
        from sklearn.metrics import f1_score

        val_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
        f1_t = torch.tensor([val_f1], device=device)
        if world > 1:
            dist.all_reduce(f1_t, op=dist.ReduceOp.AVG)
        val_f1 = f1_t.item()

        if is_main:
            vram = (
                torch.cuda.max_memory_allocated(device) / 1e6 if torch.cuda.is_available() else 0.0
            )
            rec = {
                "epoch": epoch + 1,
                "train_loss": run_loss / seen,
                "val_loss": stats[0].item(),
                "val_acc": stats[1].item(),
                "val_macro_f1": val_f1,
                "epoch_seconds": round(time.time() - t_ep, 2),
                "gpu_max_mem_mb": round(vram, 1),
                "world_size": world,
            }
            history.append(rec)
            print(json.dumps(rec), flush=True)

            if val_f1 > best_f1:
                best_f1, best_epoch, bad_epochs = val_f1, epoch + 1, 0
                torch.save(
                    {
                        "state_dict": model.module.state_dict() if world > 1 else model.state_dict(),
                        "n_bins": int(Xtr.shape[1]),
                        "classes": classes,
                        "epoch": epoch + 1,
                        "val_macro_f1": val_f1,
                    },
                    ckpt_path,
                )
            else:
                bad_epochs += 1

        # Early stopping precisa de decisao identica em todos os ranks
        stop = torch.tensor([1 if bad_epochs >= cfg["cnn"]["patience"] else 0], device=device)
        if world > 1:
            dist.broadcast(stop, src=0)
        if stop.item():
            if is_main:
                print(f"early stopping na epoca {epoch + 1}")
            break

    if is_main:
        out = {
            "history": history,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "total_seconds": round(time.time() - t0, 2),
            "device": str(device),
            "world_size": world,
            "n_params": count_parameters(model),
            "n_train": int(len(train_ds)),
            "n_val": int(len(yva)),
            "batch_size": cfg["cnn"]["batch_size"],
        }
        RESULTS.joinpath("metrics").mkdir(parents=True, exist_ok=True)
        name = "cnn_train_history_ddp.json" if world > 1 else "cnn_train_history.json"
        with open(RESULTS / "metrics" / name, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"melhor val macro-F1={best_f1:.4f} (epoca {best_epoch}) -> {ckpt_path}")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
