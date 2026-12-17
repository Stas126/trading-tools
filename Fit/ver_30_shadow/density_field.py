# field.py — плотностное поле уровней (внутридневная версия)
import numpy as np
from collections import deque

class IntradayLevelField:
    def __init__(self, sigma_atr=0.35, half_life=48, swing_order=2,
                 daily_weight=3.0, memory_bars=192):
        self.sigma = sigma_atr
        self.half_life = half_life
        self.order = swing_order
        self.daily_weight = daily_weight
        self.memory = memory_bars
        self.highs = deque(maxlen=memory_bars)
        self.lows = deque(maxlen=memory_bars)
        self.pivots = []          # (цена, возраст, atr, вес)

    def update(self, high, low):
        """Вызывать один раз на каждом закрытом баре M15."""
        self.highs.append(high)
        self.lows.append(low)
        n = len(self.highs)
        if n < self.order * 2 + 3:
            return
        rng = list(zip(self.highs, self.lows))[-14:]
        atr = sum(h - l for h, l in rng) / len(rng) or 1e-9

        h = np.array(self.highs); l = np.array(self.lows)
        i = n - 1 - self.order
        if h[i] >= h[i - self.order:i + self.order + 1].max():
            self.pivots.append((float(h[i]), self.order, atr, 1.0))
        if l[i] <= l[i - self.order:i + self.order + 1].min():
            self.pivots.append((float(l[i]), self.order, atr, 1.0))

        if n % 96 == 0:  # сутки M15: добавляем якорь high/low дня
            seg_h = list(self.highs)[-96:]
            seg_l = list(self.lows)[-96:]
            self.pivots.append((max(seg_h), 0, atr, self.daily_weight))
            self.pivots.append((min(seg_l), 0, atr, self.daily_weight))

        self.pivots = [(p, a + 1, s, w) for p, a, s, w in self.pivots if a < self.memory]

    def density(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.zeros_like(x)
        for p, age, atr, w0 in self.pivots:
            w = w0 * 0.5 ** (age / self.half_life)
            out += w * np.exp(-0.5 * ((x - p) / (self.sigma * atr)) ** 2)
        return out

    def features(self, price, atr):
        hh = 0.25 * atr
        d0 = float(self.density(price))
        grad = float((self.density(price + hh) - self.density(price - hh)) / (2 * hh))
        grid = np.linspace(price - 5 * atr, price + 5 * atr, 101)
        dg = self.density(grid)
        up = dg[grid > price].sum()
        dn = dg[grid <= price].sum()
        return {'dens': d0, 'grad': grad, 'asym': (up - dn) / (up + dn + 1e-9)}


# ---------- САМОПРОВЕРКА: запусти файл как есть ----------
if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(7)
    n = 400
    price = 1.1050 + np.cumsum(rng.normal(0, 0.0004, n))
    # два "уровня": цена отпружинивает от 1.1048 и 1.1072
    pull = 0.6 * (np.exp(-((price - 1.1048) / 0.0004) ** 2)
                  - np.exp(-((price - 1.1072) / 0.0004) ** 2))
    price = price + pull * 0.0004
    highs = price + np.abs(rng.normal(0, 0.0002, n))
    lows  = price - np.abs(rng.normal(0, 0.0002, n))

    field = IntradayLevelField()
    d_line = np.zeros(n)
    for t in range(n):
        field.update(highs[t], lows[t])
        d_line[t] = field.density(price[t])[0]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(price, color='black', lw=0.8, label='цена')
    ax2 = ax.twinx()
    ax2.plot(d_line, color='darkorange', lw=1.2, label='плотность под ценой')
    ax2.set_ylabel('плотность', color='darkorange')
    ax.set_title('САМОПРОВЕРКА: цена и плотность поля под ней')
    ax.legend(loc='upper left'); ax2.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig('field_test.png', dpi=150)
    print('Проверка окончена. В папке появился файл field_test.png — открой его и посмотри.')
    print('Последние фичи:', field.features(price[-1], 0.0004))
