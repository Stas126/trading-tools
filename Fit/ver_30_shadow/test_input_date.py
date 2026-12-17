import pandas as pd, numpy as np


if __name__ == "__main__":
    # Читаем только колонку time — файл большой, вся колонка влезает легко


    T_START = 1621999800

    for suffix in ('m15', 'h4'):
        times = pd.read_csv(f'Input\eurusd_{suffix}_dataset.csv', usecols=['time'])['time'].to_numpy()
        # 1. Ищем строку с точным совпадением
        idx = np.searchsorted(times, T_START)

        # Проверяем, что совпадение точное, а не «ближайшее большее»
        if times[idx] == T_START:
            print(f'Строка найдена: index = {idx}')
        else:
            print(f'Точного бара нет! Ближайший: index = {idx}, time = {times[idx]}')

        # 2. Читаем датасет целиком только с этой строки (пропускаем лишние строки сразу)
        df = pd.read_csv(f'Input\eurusd_{suffix}_dataset.csv', skiprows=range(1, idx))
        # первая строка файла (заголовок) не пропускается: skiprows=range(1, idx)
        # отбрасывает строки 1..idx-1, заголовок остаётся на месте

        df = df.reset_index(drop=True)
        df.to_csv(f'Input\eurusd_{suffix}_dataval.csv', index=False)
        print(df.shape)
        print(df.head(2))
        print('Первая строка time:', df['time'].iloc[0], '= наш', T_START)