import torch
from tcnmod import TCNTrader

INPUT_FEATURES = 38

# Временно модифицируем forward в TCNTrader для отладки
# Или создадим обертку, но проще поменять в классе для теста
original_forward = None


def get_tcn_output_length(model, t_list):
    model.eval()
    if hasattr(model, 'reset_buffers'):
        model.reset_buffers()

    results = []
    for t in t_list:
        x = torch.zeros(1, t, INPUT_FEATURES)
        with torch.no_grad():
            # Хак: вызываем TCN напрямую, если есть доступ,
            # или временно меняем forward.
            # Предположим, у тебя в TCNTrader есть self.tcn_network
            tcn_out = model.tcn_network(x)
            results.append((t, tcn_out.shape[1]))
    return results


if __name__ == '__main__':
    model = TCNTrader(input_features=INPUT_FEATURES, kernel_size=3)
    # Проверяем разные длины
    test_lengths = [50, 100, 120, 128, 130, 150, 200, 300]

    lengths = get_tcn_output_length(model, test_lengths)
    print(f"{'Вход (t)':<10} | {'Выход TCN (time)':<15} | {'Реально видно истории'}")
    print("-" * 60)
    for inp, out in lengths:
        visible_history = inp - out  # Сколько шагов было обрезано
        print(f"{inp:<10} | {out:<15} | {visible_history}")
