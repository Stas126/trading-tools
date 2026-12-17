import torch
import torch.nn as nn
from pytorch_tcn import TCN

class TCNTrader(nn.Module):
    def __init__(self, input_features=38, kernel_size=3, seq_len=196):
        super().__init__()
        self.seq_len = seq_len

        # Создаём веса: [1, 2, ..., seq_len], нормализуем в вероятности
        weights = torch.arange(1, seq_len + 1, dtype=torch.float32)
        weights = weights / weights.sum()  # теперь сумма весов = 1
        self.register_buffer('time_weights', weights.unsqueeze(0).unsqueeze(-1))  # [1, T, 1]

        self.tcn_network = TCN(
            num_inputs=input_features,
            input_shape='NLC',
            kernel_size=kernel_size,
            num_channels=[32, 64], #128, 128, 256, 256, 256],
            kernel_initializer='xavier_normal',
            use_gate=False,#True
            use_norm='layer_norm',
            dropout=0.2,
            dilations=[1, 2], #4, 8, 16, 32, 64],
            lookahead=False,
            activation='tanh',
            dilation_reset=True,
            embedding_mode='add',
            causal=True,
            use_skip_connections=True,
            output_activation=None,
        )

        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # TCN output: [batch, T, C]
        print(x.shape)
        out = x * self.time_weights
        tcn_out = self.tcn_network(out)
        print(tcn_out.shape)
        # Взвешенное среднее по времени: умножаем на time_weights и суммируем
        # time_weights: [1, T, 1], broadcasting сработает автоматически
        # pooled = (tcn_out * self.time_weights).sum(dim=1)  # [batch, C]
        # logits = self.head(pooled).squeeze(-1)  # [batch]
        # Стало (берем выход только для последнего временного шага):
        last_step_features = tcn_out[:, -1, :]  # [B, C] - это уже агрегированные признаки для момента T
        logits = self.head(last_step_features).squeeze(-1)  # [B]
        print(logits.shape)
        return logits

    def configure_optimizers(self):
        head_params = []
        backbone_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'head' in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        optimizer = torch.optim.AdamW([
            {'params': head_params, 'lr': 1e-4, 'weight_decay': 0.0},
            {'params': backbone_params, 'lr': 1e-5, 'weight_decay': 0.0},
        ])

        return optimizer