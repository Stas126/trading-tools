import torch
import torch.nn as nn


class CustomTCNLoss(nn.Module):
    """
    Кастомная loss-функция для трейдинговой TCN модели.

    Цели:
    1. Не дать предсказаниям схлопнуться в ноль (решает проблему Std Pred << Std Real).
    2. Максимизировать корреляцию через косинусное сходство.
    3. Сохранять точность значений через MSE.
    4. Работать только с preds и targets (без внешних весов).

    Формула:
    Loss = mse_weight * MSE(preds, targets) + cos_weight * (1 - cos_sim(preds, targets))

    Аргументы:
        mse_weight (float): вес MSE компоненты (точность значения). По умолчанию 80.0.
        cos_weight (float): вес косинусной компоненты (форма сигнала, корреляция). По умолчанию 0.5.
        bias_weight (float): вес смещениz среднего (Bias Penalty). По умолчанию 30.0.
    """

    def __init__(self, mse_weight: float = 1.0, cos_weight: float = 0.5, bias_weight: float = 5.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.cos_weight = cos_weight
        self.bias_weight = bias_weight
        self.mse_loss = nn.MSELoss()

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        mse = self.mse_loss(preds, targets)

        # Косинусная часть (форма/направление)
        preds_flat = preds.view(-1)
        targets_flat = targets.view(-1)

        norm_pred = torch.norm(preds_flat, p=2)
        norm_target = torch.norm(targets_flat, p=2)

        if norm_pred < 1e-8 or norm_target < 1e-8:
            cos_loss = torch.tensor(0.0, device=preds.device)
        else:
            dot_product = torch.dot(preds_flat, targets_flat)
            cos_sim = dot_product / (norm_pred * norm_target)
            cos_sim = torch.clamp(cos_sim, min=-1.0, max=1.0)
            cos_loss = 1.0 - cos_sim

        # Штраф за уход среднего от нуля
        mean_penalty = (preds.mean() ** 2)

        loss = (self.mse_weight * mse) + (self.cos_weight * cos_loss) + (self.bias_weight * mean_penalty)
        return loss