import torch
from tcnmodify import TCNTrader

# Создаем вход, где первые 10 шагов - нули, а на 11-м шаге резкий импульс
x = torch.zeros(1, 196, 38)
model = TCNTrader()
model.eval()
impulse_idx = 15
x[0, impulse_idx, 0] = 1.0  # Импульс на 16-м баре

with torch.no_grad():
    out = model.tcn_network(x)  # [1, 196, C]

# --- Ключевой момент: смотрим СТРОГО на последний шаг ---
last_step_value = out[0, -1, 0].item()
last_step_abs = abs(last_step_value)

# Для сравнения: смотрим на шаг, который ДОЛЖЕН видеть импульс
# Например, шаг 22 (он видит историю до 22-7=15)
near_step_value = out[0, 22, 0].item()
near_step_abs = abs(near_step_value)

print(f"Импульс на индексе: {impulse_idx}")
print(f"Значение на ПОСЛЕДНЕМ шаге (должен быть почти 0): {last_step_abs:.6f}")
print(f"Значение на шаге 22 (должен видеть импульс): {near_step_abs:.6f}")

# Дополнительно: посмотрим среднее по первым 10 и последним 10, чтобы увидеть «размытие»
start_mean = out[0, :10, 0].abs().mean().item()
end_mean = out[0, -10:, 0].abs().mean().item()
print(f"Среднее по первым 10: {start_mean:.6f}")
print(f"Среднее по последним 10: {end_mean:.6f}")