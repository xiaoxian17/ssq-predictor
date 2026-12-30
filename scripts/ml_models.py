"""
双色球 机器学习与深度学习模型：XGBoost / LSTM / Transformer

玩法：红球 01~33 选 6（无序不重复），蓝球 01~16 选 1。
设计原则：
- 严格防穿越：回测窗口 100 期仅使用回测起点之前的历史训练；最新待开奖期使用全部历史重训。
- CPU 友好：在 GitHub Actions ubuntu-latest 上总耗时约 25~45 秒。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

RED_N = 33
BLUE_N = 16


def _encode_history(history: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    reds = np.zeros((len(history), RED_N), dtype=np.float32)
    blues = np.zeros((len(history), BLUE_N), dtype=np.float32)
    for i, r in enumerate(history):
        for x in r["red"]:
            if 1 <= x <= RED_N:
                reds[i, x - 1] = 1.0
        b = int(r["blue"])
        if 1 <= b <= BLUE_N:
            blues[i, b - 1] = 1.0
    return reds, blues


def _build_ball_features(
    reds: np.ndarray,
    blues: np.ndarray,
    idx: int,
    ball: int,
    is_blue: bool,
) -> np.ndarray:
    """为第 idx 期、单个球号（0-indexed）构造严格基于 [0..idx-1] 的特征。"""
    arr = blues if is_blue else reds
    # 最近 5 期 / 15 期 / 30 期 / 60 期 出现频率
    f5 = float(arr[max(0, idx - 5) : idx, ball].mean()) if idx > 0 else 0.0
    f15 = float(arr[max(0, idx - 15) : idx, ball].mean()) if idx > 0 else 0.0
    f30 = float(arr[max(0, idx - 30) : idx, ball].mean()) if idx > 0 else 0.0
    f60 = float(arr[max(0, idx - 60) : idx, ball].mean()) if idx > 0 else 0.0

    # 当前遗漏期数
    g_start = max(0, idx - 80)
    col = arr[g_start:idx, ball]
    gap = len(col)
    for step in range(1, len(col) + 1):
        if col[-step] > 0.5:
            gap = step - 1
            break
    prev_hit = float(arr[idx - 1, ball]) if idx > 0 else 0.0

    # 上一期全局统计
    prev_r = reds[idx - 1] if idx > 0 else np.zeros(RED_N, dtype=np.float32)
    prev_r_nums = np.nonzero(prev_r)[0] + 1
    prev_sum = float(prev_r_nums.sum()) / 150.0 if len(prev_r_nums) else 0.0
    prev_odd = float((prev_r_nums % 2).sum()) / 6.0 if len(prev_r_nums) else 0.0

    n_balls = BLUE_N if is_blue else RED_N
    pos_norm = (ball + 1) / float(n_balls)
    parity = float((ball + 1) % 2)
    zone = float(ball // 11) / 2.0 if not is_blue else float(ball // 8)
    return np.asarray(
        [f5, f15, f30, f60, min(gap, 60) / 60.0, prev_hit, prev_sum, prev_odd, pos_norm, parity, zone],
        dtype=np.float32,
    )


class XGBoostSSQ:
    """使用原生 xgb.DMatrix / xgb.train，无需 scikit-learn。"""

    def __init__(self, max_draws: int = 250):
        self.max_draws = max_draws
        self.red_booster = None
        self.blue_booster = None

    def fit(self, history: List[Dict]) -> "XGBoostSSQ":
        if xgb is None or len(history) < 60:
            return self
        reds, blues = _encode_history(history)
        n = len(history)
        start = max(30, n - self.max_draws)

        Xr, yr = [], []
        Xb, yb = [], []
        for idx in range(start, n):
            for b in range(RED_N):
                Xr.append(_build_ball_features(reds, blues, idx, b, is_blue=False))
                yr.append(reds[idx, b])
            for b in range(BLUE_N):
                Xb.append(_build_ball_features(reds, blues, idx, b, is_blue=True))
                yb.append(blues[idx, b])

        params = {
            "objective": "binary:logistic",
            "max_depth": 3,
            "eta": 0.08,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "seed": 42,
            "verbosity": 0,
            "nthread": 1,
        }
        self.red_booster = xgb.train(
            params, xgb.DMatrix(np.asarray(Xr), label=np.asarray(yr)), num_boost_round=35
        )
        self.blue_booster = xgb.train(
            {**params, "seed": 137},
            xgb.DMatrix(np.asarray(Xb), label=np.asarray(yb)),
            num_boost_round=25,
        )
        return self

    def predict(self, past_history: List[Dict]) -> Tuple[List[int], int]:
        if xgb is None or self.red_booster is None or self.blue_booster is None or len(past_history) < 30:
            return [1, 2, 3, 4, 5, 6], 1
        reds, blues = _encode_history(past_history[-90:])
        idx = len(reds)
        Xr = np.asarray([_build_ball_features(reds, blues, idx, b, False) for b in range(RED_N)])
        Xb = np.asarray([_build_ball_features(reds, blues, idx, b, True) for b in range(BLUE_N)])
        pr = self.red_booster.predict(xgb.DMatrix(Xr))
        pb = self.blue_booster.predict(xgb.DMatrix(Xb))
        top_r = sorted(int(i + 1) for i in np.argsort(-pr)[:6])
        top_b = int(np.argmax(pb) + 1)
        return top_r, top_b


if torch is not None:
    class _SSQLSTMNet(nn.Module):
        def __init__(self, in_dim: int = RED_N + BLUE_N, hidden: int = 64):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
            self.red_head = nn.Linear(hidden, RED_N)
            self.blue_head = nn.Linear(hidden, BLUE_N)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            out, _ = self.lstm(x)
            h = out[:, -1, :]
            return self.red_head(h), self.blue_head(h)

    class _SSQTransformerNet(nn.Module):
        def __init__(self, seq_len: int = 12, in_dim: int = RED_N + BLUE_N, d_model: int = 48):
            super().__init__()
            self.proj = nn.Linear(in_dim, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=96, dropout=0.1, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.red_head = nn.Linear(d_model, RED_N)
            self.blue_head = nn.Linear(d_model, BLUE_N)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            _, t, _ = x.shape
            e = self.proj(x) + self.pos_emb[:, :t, :]
            out = self.encoder(e)
            h = out[:, -1, :]
            return self.red_head(h), self.blue_head(h)


class _TorchSSQWrapper:
    def __init__(self, arch: str, seq_len: int = 12, max_samples: int = 1200, epochs: int = 6):
        self.arch = arch
        self.seq_len = seq_len
        self.max_samples = max_samples
        self.epochs = epochs
        self.net = None

    def fit(self, history: List[Dict]) -> "_TorchSSQWrapper":
        if torch is None or len(history) < self.seq_len + 20:
            return self
        torch.set_num_threads(1)
        torch.manual_seed(42 if self.arch == "lstm" else 137)
        reds, blues = _encode_history(history)
        vec = np.concatenate([reds, blues], axis=1)
        n = len(vec)
        start = max(self.seq_len, n - self.max_samples)
        X = torch.tensor(np.asarray([vec[i - self.seq_len : i] for i in range(start, n)]), dtype=torch.float32)
        yr = torch.tensor(reds[start:n], dtype=torch.float32)
        yb = torch.tensor(np.argmax(blues[start:n], axis=1), dtype=torch.long)

        self.net = _SSQLSTMNet() if self.arch == "lstm" else _SSQTransformerNet(seq_len=self.seq_len)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        bce = nn.BCEWithLogitsLoss()
        ce = nn.CrossEntropyLoss()
        bs = 128
        num = len(X)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(num)
            for b0 in range(0, num, bs):
                idx = perm[b0 : b0 + bs]
                opt.zero_grad()
                rl, bl = self.net(X[idx])
                loss = bce(rl, yr[idx]) + 0.35 * ce(bl, yb[idx])
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, past_history: List[Dict]) -> Tuple[List[int], int]:
        if torch is None or self.net is None or len(past_history) < self.seq_len:
            return [1, 2, 3, 4, 5, 6], 1
        reds, blues = _encode_history(past_history[-self.seq_len :])
        vec = np.concatenate([reds, blues], axis=1)
        x = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            rl, bl = self.net(x)
            r_scores = rl[0].numpy()
            b_scores = bl[0].numpy()
            top_r = sorted(int(i + 1) for i in np.argsort(-r_scores)[:6])
            top_b = int(np.argmax(b_scores) + 1)
            return top_r, top_b


def fit_ml_bundle(train_history: List[Dict]) -> Dict[str, object]:
    bundle: Dict[str, object] = {}
    if xgb is not None:
        print(f"训练 XGBoost（{len(train_history)} 期）...")
        bundle["xgboost"] = XGBoostSSQ().fit(train_history)
    if torch is not None:
        print(f"训练 LSTM（{len(train_history)} 期）...")
        bundle["lstm"] = _TorchSSQWrapper("lstm").fit(train_history)
        print(f"训练 Transformer（{len(train_history)} 期）...")
        bundle["transformer"] = _TorchSSQWrapper("transformer").fit(train_history)
    return bundle
