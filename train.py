# ---------------------------------------------------------------
# – Balanced batches from lang_dataloader.py
# – x-transformers Encoder
# – AdamW (wd=0.01) with per-epoch linear LR decay (clamped at epoch end)
# – Gradient accumulation + Accelerate (multi-GPU, bf16)
# – Grokfast EMA grad filter (with zero-grad guard)
# – CSV logging (semicolon) + tqdm progress bar (main process)
# ---------------------------------------------------------------

import csv
import math
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from x_transformers import TransformerWrapper, Encoder, Decoder

from dataloader import build_language_dataloader
from grokfast import gradfilter_ema  # EMA filter from grokfast.py


def linear_lr(step: int, total_steps: int, lr_start=0.001, lr_end=0.00005):
    frac = step / max(total_steps - 1, 1)
    return lr_start - (lr_start - lr_end) * frac


def write_csv_header(csv_path: Path, lang_dirs):
    header = ["Epoch", "Average_Loss", "Average_Accuracy"]
    for lang in lang_dirs:
        header += [f"{lang}_total", f"{lang}_correct", f"{lang}_average_accuracy"]
    with csv_path.open("w", newline="") as f:
        csv.writer(f, delimiter=";").writerow(header)


def log_interval(csv_path: Path, epoch: int, avg_loss, avg_acc, lang_total, lang_correct):
    row = [epoch, avg_loss, avg_acc]
    for tot, cor in zip(lang_total, lang_correct):
        acc = cor / tot if tot else 0.0
        row += [tot, cor, acc]
    with csv_path.open("a", newline="") as f:
        csv.writer(f, delimiter=";").writerow(row)


class LanguageClassifier(nn.Module):
    def __init__(
            self,
            tokenizer,
            num_langs: int,
            max_len: int = 512,
            dim: int = 512,
            depth: int = 6,
            heads: int = 8,
            attn_dim_head: int = 64,
    ):
        super().__init__()

        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
        vocab_size = len(tokenizer)

        self.encoder = TransformerWrapper(
            num_tokens=vocab_size,
            max_seq_len=max_len,
            emb_dim=dim,
            attn_layers=Decoder(
                dim=dim,
                depth=depth,
                heads=heads,
                attn_dim_head=attn_dim_head,
                rotary_pos_emb=True,
                disable_abs_pos_emb=True,
            ),
        )
        if hasattr(self.encoder, "lm_head"):
            del self.encoder.lm_head

        self.to_logits = nn.Linear(dim, num_langs)

    def forward(self, input_ids, attn_mask):
        emb = self.encoder(
            input_ids,
            mask=attn_mask.bool(),
            return_embeddings=True
        )  # [B, L, dim]
        embedding = emb[:, -1, :]
        return self.to_logits(embedding)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=71)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument(
        "--log_file",
        type=str,
        default=f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    args = parser.parse_args()

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        kwargs_handlers=[ddp_kwargs],
        mixed_precision="bf16"
    )

    # Data loader
    loader = build_language_dataloader(
        root_dir=args.data_root,
        batch_size=args.batch_size,
        max_length=args.max_len,
    )
    num_langs = loader.dataset.num_langs

    # Model + optimizer + loss
    tokenizer = loader.dataset.tokenizer
    model = LanguageClassifier(
        tokenizer=tokenizer,
        num_langs=num_langs,
        max_len=args.max_len,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
    )
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    # Prepare for distributed + mixed-precision
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    # Steps per epoch (per process)
    local_steps_per_epoch = len(loader)
    opt_steps_per_epoch = math.ceil(local_steps_per_epoch / args.grad_accum)

    # CSV header on main process
    if accelerator.is_main_process:
        write_csv_header(Path(args.log_file), loader.dataset.lang_dirs)

    # Initialize learning-rate state
    current_opt_step = 0
    lr_now = linear_lr(0, opt_steps_per_epoch)
    for g in optimizer.param_groups:
        g["lr"] = lr_now

    grads = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        if accelerator.is_main_process:
            pbar = tqdm(total=local_steps_per_epoch, desc=f"Epoch {epoch}")

        int_loss = int_correct = int_total = 0
        lang_total = [0] * num_langs
        lang_correct = [0] * num_langs

        for step_idx, (ids, mask, labels) in enumerate(loader, start=1):
            with accelerator.autocast():
                logits = model(ids, mask)
                loss = criterion(logits, labels) / args.grad_accum

            accelerator.backward(loss)

            # stats
            preds = logits.argmax(dim=-1)
            correct = (preds == labels)
            int_loss += loss.item() * args.grad_accum
            int_correct += accelerator.gather(correct).sum().item()
            int_total += labels.size(0) * accelerator.num_processes
            for l in range(num_langs):
                m = labels == l
                lang_total[l] += accelerator.gather(m).sum().item()
                lang_correct[l] += accelerator.gather(correct & m).sum().item()

            # optimizer step
            if step_idx % args.grad_accum == 0:
                for p in model.parameters():
                    if p.requires_grad and p.grad is None:
                        p.grad = torch.zeros_like(p.data)
                grads = gradfilter_ema(model, grads=grads, alpha=0.99, lamb=5.0)

                # clamp step for LR (freeze at epoch-end value)
                step_for_lr = min(current_opt_step, opt_steps_per_epoch - 1)
                lr_now = linear_lr(step_for_lr, opt_steps_per_epoch)
                for g in optimizer.param_groups:
                    g["lr"] = lr_now

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                current_opt_step += 1

            # logging every micro-batch
            if accelerator.is_main_process:
                if step_idx % args.log_interval == 0:
                    avg_loss = int_loss / step_idx
                    avg_acc = int_correct / int_total
                    pbar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "acc": f"{avg_acc:.3f}",
                        "lr": f"{lr_now:.2e}"
                    })
                    log_interval(
                        Path(args.log_file),
                        epoch,
                        avg_loss,
                        avg_acc,
                        lang_total,
                        lang_correct
                    )
                pbar.update(1)

        if accelerator.is_main_process:
            pbar.close()
            avg_loss = int_loss / local_steps_per_epoch
            avg_acc = int_correct / int_total
            log_interval(
                Path(args.log_file),
                epoch,
                avg_loss,
                avg_acc,
                lang_total,
                lang_correct
            )
            accelerator.save(model.state_dict(), f"langclf_epoch{epoch}.pt")


if __name__ == "__main__":
    main()
