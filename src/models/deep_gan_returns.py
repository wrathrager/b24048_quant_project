"""Deep conditional GAN for yield-curve window generation (20x9 with 10x9 conditioning)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


TENOR_COLUMNS_9 = [
    "3 mo",
    "6 mo",
    "1 yr",
    "2 yr",
    "3 yr",
    "5 yr",
    "7 yr",
    "10 yr",
    "30 yr",
]


@dataclass
class WindowedYieldData:
    dates: pd.Series
    windows: np.ndarray  # (n, 20, 9)
    conditions: np.ndarray  # (n, 10, 9)
    targets: np.ndarray  # (n, 10, 9)


@dataclass
class TrainArtifacts:
    generator: nn.Module
    discriminator: nn.Module
    mean: np.ndarray
    std: np.ndarray
    g_losses: list[float]
    d_losses: list[float]


class Generator(nn.Module):
    def __init__(self, cond_dim: int, noise_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim + noise_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, out_dim),
        )

    def forward(self, condition: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        x = torch.cat([condition, noise], dim=1)
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self, cond_dim: int, target_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim + target_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, condition: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = torch.cat([condition, target], dim=1)
        return self.net(x)


def load_yield_curve_panel(
    *,
    csv_path: str | Path,
    tenors: list[str] | None = None,
) -> pd.DataFrame:
    tenors = tenors or TENOR_COLUMNS_9
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"date": "Date"})
    if "Date" not in df.columns:
        raise ValueError("Yield curve CSV must have a date column.")

    missing = [c for c in tenors if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required tenor columns: {missing}")

    out = df[["Date", *tenors]].copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out = out.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    for c in tenors:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    # Handle archive holes with interpolation + ffill/bfill.
    out[tenors] = out[tenors].interpolate(limit_direction="both")
    out[tenors] = out[tenors].ffill().bfill()
    return out


def make_sliding_windows(
    panel_df: pd.DataFrame,
    *,
    tenors: list[str] | None = None,
    window_len: int = 20,
    condition_len: int = 10,
) -> WindowedYieldData:
    tenors = tenors or TENOR_COLUMNS_9
    if condition_len >= window_len:
        raise ValueError("condition_len must be < window_len")

    arr = panel_df[tenors].to_numpy(dtype=float)
    dates = panel_df["Date"]
    n = arr.shape[0]
    if n < window_len:
        raise ValueError("Not enough observations for requested window length.")

    windows = np.stack([arr[i : i + window_len] for i in range(n - window_len + 1)], axis=0)
    cond = windows[:, :condition_len, :]
    target = windows[:, condition_len:, :]
    win_dates = dates.iloc[window_len - 1 :].reset_index(drop=True)
    return WindowedYieldData(dates=win_dates, windows=windows, conditions=cond, targets=target)


def train_test_split_windows(
    w: WindowedYieldData,
    *,
    split_date: str = "2019-12-31",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    mask_train = w.dates <= pd.Timestamp(split_date)
    mask_test = w.dates > pd.Timestamp(split_date)
    x_train = w.conditions[mask_train.values]
    y_train = w.targets[mask_train.values]
    x_test = w.conditions[mask_test.values]
    y_test = w.targets[mask_test.values]
    test_dates = w.dates[mask_test.values].reset_index(drop=True)

    if x_train.shape[0] < 100 or x_test.shape[0] < 20:
        raise ValueError("Insufficient train/test windows after split.")
    return x_train, y_train, x_test, y_test, test_dates


def standardize_windows(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_all = np.concatenate([x_train, y_train], axis=1)  # (n, 20, 9)
    mean = train_all.reshape(-1, train_all.shape[-1]).mean(axis=0)
    std = train_all.reshape(-1, train_all.shape[-1]).std(axis=0)
    std = np.where(std < 1e-8, 1e-8, std)

    def z(v: np.ndarray) -> np.ndarray:
        return (v - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)

    return z(x_train), z(y_train), z(x_test), z(y_test), mean, std


def train_deep_cgan(
    x_train_std: np.ndarray,
    y_train_std: np.ndarray,
    *,
    noise_dim: int = 64,
    batch_size: int = 64,
    epochs: int = 60,
    lr: float = 1e-4,
    lambda_l1: float = 20.0,
    device: str | None = None,
) -> TrainArtifacts:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    cond_dim = x_train_std.shape[1] * x_train_std.shape[2]
    target_dim = y_train_std.shape[1] * y_train_std.shape[2]

    G = Generator(cond_dim=cond_dim, noise_dim=noise_dim, out_dim=target_dim).to(device)
    D = Discriminator(cond_dim=cond_dim, target_dim=target_dim).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCELoss()
    l1 = nn.L1Loss()

    x_t = torch.tensor(x_train_std.reshape(x_train_std.shape[0], -1), dtype=torch.float32)
    y_t = torch.tensor(y_train_std.reshape(y_train_std.shape[0], -1), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=True)

    g_losses: list[float] = []
    d_losses: list[float] = []

    for _ in range(epochs):
        g_epoch = 0.0
        d_epoch = 0.0
        batches = 0
        for cond_b, real_b in loader:
            batches += 1
            cond_b = cond_b.to(device)
            real_b = real_b.to(device)
            n = cond_b.size(0)

            real_label = torch.ones((n, 1), device=device)
            fake_label = torch.zeros((n, 1), device=device)

            # Train discriminator
            z = torch.randn((n, noise_dim), device=device)
            fake_b = G(cond_b, z).detach()
            d_real = D(cond_b, real_b)
            d_fake = D(cond_b, fake_b)
            d_loss = bce(d_real, real_label) + bce(d_fake, fake_label)
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # Train generator
            z = torch.randn((n, noise_dim), device=device)
            gen_b = G(cond_b, z)
            dg = D(cond_b, gen_b)
            g_adv = bce(dg, real_label)
            g_rec = l1(gen_b, real_b)
            g_loss = g_adv + lambda_l1 * g_rec
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            g_epoch += float(g_loss.item())
            d_epoch += float(d_loss.item())

        g_losses.append(g_epoch / max(1, batches))
        d_losses.append(d_epoch / max(1, batches))

    return TrainArtifacts(
        generator=G,
        discriminator=D,
        mean=np.zeros(x_train_std.shape[-1]),  # filled by caller
        std=np.ones(x_train_std.shape[-1]),  # filled by caller
        g_losses=g_losses,
        d_losses=d_losses,
    )


@torch.no_grad()
def generate_targets(
    generator: nn.Module,
    x_std: np.ndarray,
    *,
    noise_dim: int = 64,
    n_samples: int = 1,
    target_len: int = 10,
    num_features: int = 9,
    device: str | None = None,
) -> np.ndarray:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    generator.eval()
    cond = torch.tensor(x_std.reshape(x_std.shape[0], -1), dtype=torch.float32, device=device)
    preds = []
    for _ in range(n_samples):
        z = torch.randn((cond.size(0), noise_dim), device=device)
        p = generator(cond, z).cpu().numpy().reshape(x_std.shape[0], target_len, num_features)
        preds.append(p)
    return np.mean(np.stack(preds, axis=0), axis=0)


def inverse_standardize(arr_std: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return arr_std * std.reshape(1, 1, -1) + mean.reshape(1, 1, -1)
