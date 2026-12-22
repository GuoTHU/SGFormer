"""Select the best checkpoint by Dice at 0.5 on validation pixels from the training image."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..losses import VesselLoss
from ..metrics import THRESHOLD, binarize, compute_metrics
from ..utils.checkpoint import save_checkpoint
from ..utils.logger import get_logger


class Trainer:
    def __init__(self, cfg: dict, model: torch.nn.Module, device: torch.device,
                 save_dir: str | Path, logger=None):
        self.cfg = cfg
        self.model = model.to(device)
        self.device = device
        self.save_dir = Path(save_dir)
        self.epochs = cfg["train"]["epochs"]
        self.log_interval = cfg["train"]["log_interval"]
        self.save_every = cfg["train"].get("save_every", 0)
        self.logger = logger or get_logger("train", self.save_dir)

        self.loss_fn = VesselLoss(cfg["loss"]["pos_weight"], cfg["loss"]["tail_neg"]).to(device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"],
        )
        self.best_dice = -1.0
        self.history: list[dict] = []

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> list[dict]:
        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, epoch)
            val_loss, val_metrics = self._evaluate(val_loader)

            row = {"epoch": epoch, "train_loss": train_loss,
                   "val_loss": val_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
            self.history.append(row)
            self.logger.info(
                f"epoch {epoch:3d}/{self.epochs} | train_loss {train_loss:.4f} | "
                f"val_loss {val_loss:.4f} | val_dice@0.5 {val_metrics['dice']:.4f} | "
                f"val_auc {val_metrics['auc']:.4f}"
            )
            self._write_history(row)
            improved = val_metrics["dice"] > self.best_dice
            if improved:
                self.best_dice = val_metrics["dice"]
            periodic = self.save_every and epoch % self.save_every == 0
            if improved or periodic or epoch == self.epochs:
                state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                         "model_name": self.cfg["model"]["name"], "epoch": epoch,
                         "val_dice": val_metrics["dice"], "threshold": THRESHOLD}
                if improved:
                    save_checkpoint(state, self.save_dir, "best.pt")
                    self.logger.info(f"  -> Saved best.pt with val_dice@0.5={self.best_dice:.4f}")
                if periodic:
                    save_checkpoint(state, self.save_dir, f"epoch_{epoch:04d}.pt")
                if epoch == self.epochs:
                    save_checkpoint(state, self.save_dir, "last.pt")

        self._plot_curves()
        self.logger.info(f"Training complete, best val_dice = {self.best_dice:.4f}")
        return self.history

    def _plot_curves(self):
        """Save the training curves once at the end of the run."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False

            ep = [r["epoch"] for r in self.history]
            fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)

            axes[0].plot(ep, [r["train_loss"] for r in self.history], label="train_loss")
            axes[0].plot(ep, [r["val_loss"] for r in self.history], label="val_loss")
            axes[0].set_yscale("log")
            axes[0].set_ylabel("loss (log)")
            axes[0].legend(fontsize=9)
            axes[0].grid(alpha=0.3)

            dice_curve = [r["val_dice"] for r in self.history]
            axes[1].plot(ep, dice_curve, label="val Dice@0.5")
            best_i = int(np.argmax(dice_curve))
            axes[1].axvline(ep[best_i], color="gray", ls=":", lw=1)
            axes[1].annotate(f"best {dice_curve[best_i]:.4f} @ep{ep[best_i]}",
                             (ep[best_i], dice_curve[best_i]), textcoords="offset points",
                             xytext=(6, -14), fontsize=9)
            axes[1].set_ylabel("Dice")
            axes[1].legend(fontsize=9)
            axes[1].grid(alpha=0.3)

            axes[2].plot(ep, [r["val_auc"] for r in self.history], color="#d62728")
            axes[2].set_ylabel("val AUC")
            axes[2].set_xlabel("epoch")
            axes[2].grid(alpha=0.3)

            fig.suptitle(f"SGFormer {self.cfg['model']['name']}")
            fig.tight_layout()
            fig.savefig(self.save_dir / "curves.png", dpi=110)
            plt.close(fig)
        except Exception as e:  # noqa: BLE001 — Plotting errors should not interrupt training.
            self.logger.warning(f"Could not plot training curves. {e}")

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total, count = 0.0, 0
        for step, batch in enumerate(loader, 1):
            *inputs, y, valid = [x.to(self.device) for x in batch]
            logits = self.model(*inputs)
            loss = self.loss_fn(logits, y, valid)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch={epoch} step={step}")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            n = int(valid.sum().item())
            total += loss.item() * max(n, 1)
            count += n
            if step % self.log_interval == 0:
                self.logger.info(f"  epoch {epoch} step {step}/{len(loader)} loss {loss.item():.4f}")
        return total / max(count, 1)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader):
        self.model.eval()
        total, count = 0.0, 0
        logits_all, y_all, v_all = [], [], []
        for batch in loader:
            *inputs, y, valid = [x.to(self.device) for x in batch]
            logits = self.model(*inputs)
            loss = self.loss_fn(logits, y, valid)
            n = int(valid.sum().item())
            total += loss.item() * max(n, 1)
            count += n
            logits_all.append(logits.cpu())
            y_all.append(y.cpu())
            v_all.append(valid.cpu())

        logits = torch.cat(logits_all)
        y = torch.cat(y_all)
        v = torch.cat(v_all)
        prob = torch.sigmoid(logits).numpy()
        metrics = compute_metrics(prob, binarize(prob), y.numpy(), mask=v.numpy())
        return total / max(count, 1), metrics

    def _write_history(self, row: dict):
        with (self.save_dir / "history.csv").open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if len(self.history) == 1:
                writer.writeheader()
            writer.writerow(row)
