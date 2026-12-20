from __future__ import annotations

import copy
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from feature_engineering import CORE_FEATURE_GROUPS
from phase3_models import build_all_folds, finalize_run, get_baseline_refs
from utils import SEED, TARGET_COL, ensure_dirs, load_data, load_folds, set_global_seed

warnings.filterwarnings("ignore", category=UserWarning)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    def __init__(
        self,
        num_dim: int,
        cat_cardinalities: list[int],
        hidden_dim: int = 192,
        n_blocks: int = 2,
        dropout: float = 0.25,
        emb_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total = 0
        for card in cat_cardinalities:
            dim = min(16, max(4, (card + 1) // 2))
            self.embeddings.append(nn.Embedding(card + 1, dim))
            emb_total += dim
        self.emb_drop = nn.Dropout(emb_dropout)
        self.input_proj = nn.Linear(num_dim + emb_total, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = self.emb_drop(torch.cat(embs, dim=1))
        x = torch.cat([x_num, x_emb], dim=1)
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def _encode_fold_tensors(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    imp = SimpleImputer(strategy="median")
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=seed)
    sc = StandardScaler()

    tr_num = sc.fit_transform(qt.fit_transform(imp.fit_transform(X_tr[num_cols])))
    va_num = sc.transform(qt.transform(imp.transform(X_va[num_cols])))
    te_num = sc.transform(qt.transform(imp.transform(X_te[num_cols])))

    tr_num = np.clip(tr_num, -5.0, 5.0).astype(np.float32)
    va_num = np.clip(va_num, -5.0, 5.0).astype(np.float32)
    te_num = np.clip(te_num, -5.0, 5.0).astype(np.float32)

    tr_cat_list, va_cat_list, te_cat_list, cards = [], [], [], []
    for c in cat_cols:
        uniq = sorted(X_tr[c].astype(str).unique().tolist())
        mapping = {v: i + 1 for i, v in enumerate(uniq)}  # 0 reserved for unseen/UNK
        cards.append(len(uniq))
        tr_cat_list.append(X_tr[c].astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
        va_cat_list.append(X_va[c].astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
        te_cat_list.append(X_te[c].astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))

    tr_cat = np.stack(tr_cat_list, axis=1)
    va_cat = np.stack(va_cat_list, axis=1)
    te_cat = np.stack(te_cat_list, axis=1)
    return tr_num, va_num, te_num, tr_cat, va_cat, te_cat, cards


def train_one_seed(
    tr_num: np.ndarray,
    tr_cat: np.ndarray,
    y_tr: np.ndarray,
    va_num: np.ndarray,
    va_cat: np.ndarray,
    y_va: np.ndarray,
    te_num: np.ndarray,
    te_cat: np.ndarray,
    cards: list[int],
    seed: int,
    max_epochs: int = 35,
    patience: int = 7,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TabularResNet(
        num_dim=tr_num.shape[1],
        cat_cardinalities=cards,
        hidden_dim=192,
        n_blocks=2,
        dropout=0.25,
        emb_dropout=0.10,
    ).to(device)

    ds_tr = TensorDataset(
        torch.from_numpy(tr_num),
        torch.from_numpy(tr_cat),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

    t_va_num = torch.from_numpy(va_num).to(device)
    t_va_cat = torch.from_numpy(va_cat).to(device)
    t_te_num = torch.from_numpy(te_num).to(device)
    t_te_cat = torch.from_numpy(te_cat).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for bx_num, bx_cat, by in loader_tr:
            bx_num, bx_cat, by = bx_num.to(device), bx_cat.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx_num, bx_cat)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(t_va_num, t_va_cat)).cpu().numpy()
        va_loss = float(log_loss(y_va, np.clip(va_probs, 1e-7, 1.0 - 1e-7)))

        if va_loss < best_loss - 1e-6:
            best_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_final = torch.sigmoid(model(t_va_num, t_va_cat)).cpu().numpy().astype(np.float64)
        te_final = torch.sigmoid(model(t_te_num, t_te_cat)).cpu().numpy().astype(np.float64)
    return va_final, te_final, best_epoch


def main() -> None:
    set_global_seed(SEED)
    ensure_dirs()
    torch.set_num_threads(min(8, torch.get_num_threads()))

    train, test = load_data()
    folds = load_folds()
    baseline_ll, baseline_f1 = get_baseline_refs()
    y = train[TARGET_COL].values.astype(np.int64)

    nn_groups = list(CORE_FEATURE_GROUPS) + ["G1_recency_waves", "G6c_nested_te", "G_poutcome_housing"]
    print("=" * 105)
    print(f"PHASE 3.7: PYTORCH TABULAR RESNET (2 seeds x 5 folds) | Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Feature groups: {nn_groups}")
    print("=" * 105)

    t0 = time.time()
    fold_data = build_all_folds(train, test, folds, nn_groups, cat_as_str=True, te_smoothing=20.0)
    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)
    epochs_used = []
    n_seeds = 2

    for fd in fold_data:
        f = fd["fold"]
        tr_num, va_num, te_num, tr_cat, va_cat, te_cat, cards = _encode_fold_tensors(
            fd["X_tr"], fd["X_va"], fd["X_te"], fd["cat_cols"], seed=SEED + f
        )
        fold_va = np.zeros(len(fd["y_va"]), dtype=np.float64)
        fold_te = np.zeros(len(test), dtype=np.float64)
        for s_idx in range(n_seeds):
            vp, tp, ep = train_one_seed(
                tr_num,
                tr_cat,
                fd["y_tr"],
                va_num,
                va_cat,
                fd["y_va"],
                te_num,
                te_cat,
                cards,
                seed=SEED + f * 17 + s_idx * 1009,
            )
            fold_va += vp / n_seeds
            fold_te += tp / n_seeds
            epochs_used.append(ep)
        oof[fd["va_mask"]] = fold_va
        test_preds += fold_te / 5.0
        fold_ll = float(log_loss(fd["y_va"], np.clip(fold_va, 1e-7, 1.0 - 1e-7)))
        print(f"  Fold {f}: LL={fold_ll:.6f} (epochs={epochs_used[-n_seeds:]})")

    elapsed = time.time() - t0
    finalize_run(
        run_name="p3_pytorch_resnet",
        model_family="PyTorch-ResNet",
        groups=nn_groups,
        n_features=fold_data[0]["X_tr"].shape[1],
        oof=oof,
        test_preds=test_preds,
        y=y,
        folds=folds,
        baseline_ll=baseline_ll,
        baseline_f1=baseline_f1,
        notes=f"2seeds; mean_ep={np.mean(epochs_used):.1f}; {elapsed:.1f}s",
    )


if __name__ == "__main__":
    main()
