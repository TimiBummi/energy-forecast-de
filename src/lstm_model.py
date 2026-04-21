"""
lstm_model.py
PyTorch LSTM forecaster with three decoder variants for day-ahead load forecasting.

Decoder types
-------------
direct   : encoder LSTM -> final hidden -> Linear(hidden_size, horizon)
recursive: encoder LSTM -> step-by-step Linear(hidden_size, 1) with 50 % teacher forcing
seq2seq  : encoder LSTM + separate decoder LSTM, Linear(hidden_size, 1) per step,
           50 % teacher forcing
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LSTMForecaster(nn.Module):
    """LSTM-based day-ahead electricity load forecaster.

    Parameters
    ----------
    input_size : int
        Number of input features per time step.
    hidden_size : int
        Number of units in each LSTM layer.
    num_layers : int
        Number of stacked LSTM layers.
    horizon : int
        Number of hours to forecast (default 24).
    decoder_type : {'direct', 'recursive', 'seq2seq'}
        Output generation strategy (see module docstring).
    dropout : float
        Dropout applied between LSTM layers (only active when num_layers > 1).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        horizon: int = 24,
        decoder_type: str = "direct",
        dropout: float = 0.1,
    ):
        super().__init__()

        if decoder_type not in ("direct", "recursive", "seq2seq"):
            raise ValueError(
                f"decoder_type must be 'direct', 'recursive', or 'seq2seq', "
                f"got '{decoder_type}'"
            )

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon = horizon
        self.decoder_type = decoder_type

        lstm_dropout = dropout if num_layers > 1 else 0.0

        # --- Encoder (shared by all variants) ---
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )

        # --- Decoder heads ---
        if decoder_type == "direct":
            self.fc_out = nn.Linear(hidden_size, horizon)

        elif decoder_type == "recursive":
            # One-step prediction head; input to each step is a single value
            self.step_fc = nn.Linear(hidden_size, 1)
            # A small linear to project the scalar feedback into hidden_size
            # so it can serve as the next LSTM input
            self.feedback_proj = nn.Linear(1, input_size)

        elif decoder_type == "seq2seq":
            self.decoder_lstm = nn.LSTM(
                input_size=1,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=lstm_dropout,
            )
            self.step_fc = nn.Linear(hidden_size, 1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x, targets=None):
        """Run a forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, lookback, input_size)
            Input sequence.
        targets : torch.Tensor or None, shape (batch, horizon)
            Ground-truth future values.  Required during training for
            teacher forcing in 'recursive' and 'seq2seq' modes.

        Returns
        -------
        torch.Tensor, shape (batch, horizon)
        """
        use_teacher_forcing = (
            self.training
            and targets is not None
            and torch.rand(1).item() < 0.5
        )

        # --- Encoder ---
        enc_out, (h_n, c_n) = self.encoder(x)
        # h_n: (num_layers, batch, hidden_size)

        if self.decoder_type == "direct":
            return self._forward_direct(h_n)

        elif self.decoder_type == "recursive":
            return self._forward_recursive(x, h_n, c_n, targets, use_teacher_forcing)

        else:  # seq2seq
            return self._forward_seq2seq(h_n, c_n, targets, use_teacher_forcing)

    # ------------------------------------------------------------------
    # Decoder helpers
    # ------------------------------------------------------------------

    def _forward_direct(self, h_n):
        """Direct multi-output decoder: last hidden state -> Linear -> horizon."""
        # Take the top-layer hidden state
        top_hidden = h_n[-1]  # (batch, hidden_size)
        return self.fc_out(top_hidden)  # (batch, horizon)

    def _forward_recursive(self, x, h_n, c_n, targets, use_teacher_forcing):
        """Recursive one-step decoder with optional teacher forcing."""
        batch_size = x.size(0)
        outputs = []

        # Seed: last observed value in the input sequence (scalar per sample)
        last_val = x[:, -1, 0:1]  # (batch, 1) — use first feature as proxy for load

        h, c = h_n, c_n  # carry encoder hidden state into decoder loop

        for step in range(self.horizon):
            # Project scalar -> input_size for LSTM compatibility
            step_input = self.feedback_proj(last_val)       # (batch, input_size)
            step_input = step_input.unsqueeze(1)            # (batch, 1, input_size)

            _, (h, c) = self.encoder(step_input, (h, c))

            pred = self.step_fc(h[-1])                      # (batch, 1)
            outputs.append(pred)

            if use_teacher_forcing and targets is not None:
                last_val = targets[:, step: step + 1]       # (batch, 1)
            else:
                last_val = pred                              # (batch, 1)

        return torch.cat(outputs, dim=1)                    # (batch, horizon)

    def _forward_seq2seq(self, h_n, c_n, targets, use_teacher_forcing):
        """Seq2seq decoder: separate LSTM driven by encoder hidden state."""
        batch_size = h_n.size(1)
        outputs = []

        h, c = h_n, c_n
        # Decoder is seeded with a zero token
        dec_input = torch.zeros(batch_size, 1, 1, device=h_n.device)  # (batch, 1, 1)

        for step in range(self.horizon):
            dec_out, (h, c) = self.decoder_lstm(dec_input, (h, c))
            pred = self.step_fc(dec_out.squeeze(1))         # (batch, 1)
            outputs.append(pred)

            if use_teacher_forcing and targets is not None:
                dec_input = targets[:, step: step + 1].unsqueeze(2)  # (batch, 1, 1)
            else:
                dec_input = pred.unsqueeze(2)               # (batch, 1, 1)

        return torch.cat(outputs, dim=1)                    # (batch, horizon)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    """Train *model* for one epoch.

    Parameters
    ----------
    model : LSTMForecaster
    dataloader : torch.utils.data.DataLoader
        Yields (X_batch, y_batch) pairs.
    optimizer : torch.optim.Optimizer
    criterion : callable
        Loss function, e.g. ``nn.MSELoss()``.
    device : torch.device or str

    Returns
    -------
    float
        Mean loss over all batches.
    """
    model.train()
    total_loss = 0.0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        preds = model(X_batch, targets=y_batch)     # teacher forcing when training
        loss = criterion(preds, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """Evaluate *model* on a DataLoader.

    Parameters
    ----------
    model : LSTMForecaster
    dataloader : torch.utils.data.DataLoader
    criterion : callable
    device : torch.device or str

    Returns
    -------
    mean_loss : float
    predictions : np.ndarray, shape (n_samples, horizon)
        All predictions concatenated in DataLoader order.
    """
    model.eval()
    total_loss = 0.0
    all_preds = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            preds = model(X_batch)                  # no teacher forcing at eval time
            loss = criterion(preds, y_batch)
            total_loss += loss.item()
            all_preds.append(preds.cpu().numpy())

    mean_loss = total_loss / len(dataloader)
    predictions = np.concatenate(all_preds, axis=0)
    return mean_loss, predictions


def create_dataloaders(X_train, y_train, X_val, y_val, batch_size=64):
    """Wrap numpy arrays in PyTorch DataLoaders.

    Parameters
    ----------
    X_train, X_val : np.ndarray, shape (n_samples, lookback, n_features)
    y_train, y_val : np.ndarray, shape (n_samples, horizon)
    batch_size : int

    Returns
    -------
    train_loader : DataLoader  (shuffled)
    val_loader   : DataLoader  (not shuffled)
    """
    def _make_loader(X, y, shuffle):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        dataset = TensorDataset(X_t, y_t)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    train_loader = _make_loader(X_train, y_train, shuffle=True)
    val_loader = _make_loader(X_val, y_val, shuffle=False)
    return train_loader, val_loader
