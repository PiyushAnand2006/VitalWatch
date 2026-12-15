"""One causal recurrent prediction per real patient-hour."""

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

if __package__:
    from .temporal import VITALS
else:
    from temporal import VITALS

timing = [v + suffix for suffix in ("_missing", "_elapsed") for v in VITALS]
VARIANTS = {
    "lstm": VITALS,
    "gru": VITALS,
    "gru_mask_time": VITALS + timing,
    "gru_baseline": VITALS + timing + [v + "_deviation" for v in VITALS],
}


class RiskRNN(nn.Module):
    def __init__(self, name, hidden_size=48):
        super().__init__()
        layer = nn.LSTM if name == "lstm" else nn.GRU
        self.rnn = layer(len(VARIANTS[name]), hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        states, _ = self.rnn(x)
        return self.output(states).squeeze(-1)


def inputs(rows, columns):
    x = rows[columns].copy()
    elapsed = x.filter(regex="_elapsed$").columns
    x[elapsed] = x[elapsed].fillna(-1)
    return x


def pad_batch(stays):
    batch = pad_sequence(stays, batch_first=True, padding_value=0.0)
    mask = torch.arange(batch.size(1))[None, :] < torch.tensor(list(map(len, stays)))[:, None]
    return batch[:, :, :-1], batch[:, :, -1], mask


def make_loader(rows, scaler, shuffle=False):
    x = scaler.transform(inputs(rows, scaler.feature_names_in_))
    # Zero after standardizing is the training mean.
    values = np.column_stack([np.nan_to_num(x), rows.target.to_numpy(dtype=np.float32)])
    lengths = rows.groupby("patient_id", sort=False).size().tolist()
    stays = torch.from_numpy(values).float().split(lengths)
    return DataLoader(stays, batch_size=128, shuffle=shuffle, collate_fn=pad_batch)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    scores = []
    for x, _, mask in loader:
        logits = model(x.to(device))
        scores.append(logits[mask.to(device)].sigmoid().cpu())
    return torch.cat(scores).numpy()
