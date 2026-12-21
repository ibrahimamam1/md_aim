"""
recurrent_policies.py
---------------------
Recurrent policy definitions for baseline PPO variants (LSTM / GRU).

Requires ``sb3-contrib`` (imported only when recurrent architectures are used).
"""

import torch
import torch.nn as nn

try:
    from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
except ImportError as exc:
    raise ImportError(
        "sb3-contrib is required for GRU/LSTM policies. "
        "Install it in your training environment with: pip install sb3-contrib"
    ) from exc


class GRUAsLSTM(nn.Module):
    """Wraps ``nn.GRU`` to match the ``nn.LSTM`` interface used by sb3-contrib.

    ``RecurrentActorCriticPolicy`` and ``RecurrentRolloutBuffer`` expect hidden
    states to be a 2-tuple ``(h, c)`` and read ``input_size`` / ``hidden_size`` /
    ``num_layers``. This wrapper stores the GRU hidden state in ``h`` and keeps
    ``c`` as zeros so all sb3-contrib sequence-processing and buffer logic
    works unchanged.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = bool(kwargs.get("batch_first", False))
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, **kwargs)

    def forward(self, x: torch.Tensor, states):
        h_0 = states[0] if isinstance(states, tuple) else states
        output, h_n = self.gru(x, h_0)
        return output, (h_n, torch.zeros_like(h_n))


class GRUActorCriticPolicy(RecurrentActorCriticPolicy):
    """``RecurrentActorCriticPolicy`` variant that uses GRU instead of LSTM."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.lstm_actor = GRUAsLSTM(
            self.features_dim,
            self.lstm_output_dim,
            num_layers=self.lstm_hidden_state_shape[0],
            **self.lstm_kwargs,
        )
        if self.lstm_critic is not None:
            self.lstm_critic = GRUAsLSTM(
                self.features_dim,
                self.lstm_output_dim,
                num_layers=self.lstm_hidden_state_shape[0],
                **self.lstm_kwargs,
            )

        # Rebind optimizer so it tracks the GRU parameters instead of replaced LSTMs.
        lr_schedule = kwargs.get("lr_schedule", args[2] if len(args) > 2 else None)
        initial_lr = lr_schedule(1) if callable(lr_schedule) else self.optimizer.param_groups[0]["lr"]
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=initial_lr,
            **self.optimizer_kwargs,
        )
