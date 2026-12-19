"""
Saf NumPy 2 katmanli MLP: Input -> Dense(ReLU) -> Dense(Sigmoid).
He baslatma, ozellik standardizasyonu, agirlikli Binary Cross-Entropy + L2, manuel backprop,
momentumlu mini-batch SGD. torch / sklearn YOK.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def binary_prf(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    pred = (y_prob >= threshold).astype(int)
    y = y_true.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


class MLP:
    def __init__(self, input_dim: int, hidden_dim: int = 16, lr: float = 0.05, l2: float = 1e-3,
                 momentum: float = 0.9, seed: int = 0) -> None:
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        self.lr, self.l2, self.momentum = lr, l2, momentum
        rng = np.random.default_rng(seed)
        self.rng = rng
        # He initialization
        self.W1 = rng.standard_normal((input_dim, hidden_dim)) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.standard_normal((hidden_dim, 1)) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(1)
        self.mean = np.zeros(input_dim)
        self.std = np.ones(input_dim)

    # ------------------------------------------------------------------ cekirdek
    def _forward(self, Xs: np.ndarray):
        z1 = Xs @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.W2 + self.b2
        return z1, a1, sigmoid(z2)

    @staticmethod
    def _weights(y: np.ndarray, pos_weight: float) -> np.ndarray:
        return np.where(y == 1, pos_weight, 1.0)

    def _loss(self, Xs: np.ndarray, y: np.ndarray, pos_weight: float = 1.0, with_l2: bool = False) -> float:
        _, _, p = self._forward(Xs)
        p = np.clip(p[:, 0], 1e-12, 1 - 1e-12)
        bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        loss = float(np.mean(self._weights(y, pos_weight) * bce))
        if with_l2:
            loss += 0.5 * self.l2 * float((self.W1 ** 2).sum() + (self.W2 ** 2).sum())
        return loss

    def _grads(self, Xs: np.ndarray, y: np.ndarray, pos_weight: float = 1.0):
        B = len(y)
        z1, a1, p = self._forward(Xs)
        dz2 = (p - y[:, None]) * self._weights(y, pos_weight)[:, None] / B   # d(agirlikli BCE)/dz2
        dW2 = a1.T @ dz2 + self.l2 * self.W2
        db2 = dz2.sum(axis=0)
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)
        dW1 = Xs.T @ dz1 + self.l2 * self.W1
        db1 = dz1.sum(axis=0)
        return dW1, db1, dW2, db2

    # ------------------------------------------------------------------ egitim
    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            epochs: int = 60, batch_size: int = 64, pos_weight: Union[str, float] = "auto", patience: int = 0,
            verbose: bool = True, log_every: int = 1) -> List[Dict[str, float]]:
        y = y.astype(np.float64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xs = self._standardize(X)
        Xv = self._standardize(X_val) if X_val is not None else None
        yv = y_val.astype(np.float64) if y_val is not None else None

        if pos_weight == "auto":
            n_pos = max(float(y.sum()), 1.0)
            pos_weight = float(np.clip((len(y) - n_pos) / n_pos, 1.0, 10.0))
        pos_weight = float(pos_weight)

        vel = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.b2)]
        history: List[Dict[str, float]] = []
        best_val, best_params, since_best = np.inf, None, 0

        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(y))
            for s in range(0, len(y), batch_size):
                idx = order[s:s + batch_size]
                grads = self._grads(Xs[idx], y[idx], pos_weight)
                for k, (param, g) in enumerate(zip((self.W1, self.b1, self.W2, self.b2), grads)):
                    vel[k] = self.momentum * vel[k] - self.lr * g
                    param += vel[k]

            rec = {"epoch": epoch, "train_loss": self._loss(Xs, y, pos_weight)}
            if Xv is not None:
                rec["val_loss"] = self._loss(Xv, yv, pos_weight)
                rec.update({f"val_{k}": v for k, v in binary_prf(yv, self._forward(Xv)[2][:, 0]).items()})
                if rec["val_loss"] < best_val - 1e-6:
                    best_val, since_best = rec["val_loss"], 0
                    best_params = [p.copy() for p in (self.W1, self.b1, self.W2, self.b2)]
                    rec["best"] = True
                else:
                    since_best += 1
            history.append(rec)
            if verbose and (epoch % log_every == 0 or epoch == 1 or epoch == epochs):
                msg = f"epoch {epoch:3d} | train_loss {rec['train_loss']:.4f}"
                if "val_loss" in rec:
                    msg += (f" | val_loss {rec['val_loss']:.4f} | P {rec['val_precision']:.3f} "
                            f"R {rec['val_recall']:.3f} F1 {rec['val_f1']:.3f}" + (" *" if rec.get("best") else ""))
                print(msg)
            if patience and since_best >= patience:
                if verbose:
                    print(f"Erken durdurma: {patience} epoch'tur val_loss iyilesmedi (epoch {epoch}).")
                break

        if best_params is not None:   # en iyi val_loss agirliklarini geri yukle
            self.W1, self.b1, self.W2, self.b2 = best_params
        self.pos_weight_ = pos_weight
        return history

    # ------------------------------------------------------------------ tahmin
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._forward(self._standardize(X))[2][:, 0]

    def numerical_gradient_check(self, Xs: np.ndarray, y: np.ndarray, pos_weight: float = 1.0, eps: float = 1e-5) -> float:
        """Analitik gradyanlari sonlu farklarla karsilastirir; en buyuk bagil hatayi doner (~1e-7 beklenir)."""
        y = y.astype(np.float64)
        analytic = self._grads(Xs, y, pos_weight)
        worst = 0.0
        for param, g in zip((self.W1, self.b1, self.W2, self.b2), analytic):
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            for _ in it:
                ix = it.multi_index
                old = param[ix]
                param[ix] = old + eps; lp = self._loss(Xs, y, pos_weight, with_l2=True)
                param[ix] = old - eps; lm = self._loss(Xs, y, pos_weight, with_l2=True)
                param[ix] = old
                num = (lp - lm) / (2 * eps)
                worst = max(worst, abs(num - g[ix]) / max(1e-8, abs(num) + abs(g[ix])))
        return worst

    # ------------------------------------------------------------------ kaydet / yukle
    def save(self, path: str) -> None:
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, mean=self.mean, std=self.std,
                 hparams=np.array([self.input_dim, self.hidden_dim, self.lr, self.l2, self.momentum]))

    @classmethod
    def load(cls, path: str) -> "MLP":
        d = np.load(path, allow_pickle=False)
        hp = d["hparams"]
        m = cls(int(hp[0]), int(hp[1]), float(hp[2]), float(hp[3]), float(hp[4]))
        m.W1, m.b1, m.W2, m.b2, m.mean, m.std = (d[k] for k in ("W1", "b1", "W2", "b2", "mean", "std"))
        return m
