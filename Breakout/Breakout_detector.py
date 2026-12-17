import numpy as np
import math
from datetime import datetime
from scipy.stats import gaussian_kde

class BreakoutDetector:
    """Ищет пики плотности цены и сигнализирует о пробое уровня ценой close."""

    def __init__(self, lookback=300, grid_points=300, bw=0.04,
                 min_density_frac=0.5, min_peak_dist_atr=0.5,
                 log_levels=True):
        self.lookback = lookback
        self.grid_points = grid_points
        self.bw = bw
        self.min_density_frac = min_density_frac
        self.min_peak_dist_atr = min_peak_dist_atr
        self.levels = []
        self._last_prices = None
        self._last_logged_levels = None     # для сравнения с предыдущим набором
        self.log_levels = log_levels

    def extend_with_round_levels(self, levels, close, step=0.0010, n_ahead=14):
        """
        levels: список уровней (кортежи или числа, как у тебя хранится сейчас)
        close: текущая цена
        step: шаг круглой сетки (0.0010 = 10 пунктов; крупные .xx00/.xx50
              попадут в сетку автоматически, если добавить шаг 0.0050)
        n_ahead: сколько уровней достроить за каждую границу
        Возвращает дополненный отсортированный список.
        """
        lows, highs = min(levels), max(levels)
        added = []

        # вверх от самого верхнего уровня
        top = math.ceil((highs + 1e-9) / step) * step
        for k in range(n_ahead):
            added.append(top + k * step)

        # вниз от самого нижнего
        bot = math.floor((lows - 1e-9) / step) * step
        for k in range(n_ahead):
            added.append(bot - k * step)

        # слияние без дублей: существующий уровень побеждает круглый
        existing = set(round(l, 5) for l in levels)
        merged = list(levels)
        for lv in added:
            lv = round(lv, 5)
            if lv not in existing:
                merged.append(lv)
        merged.sort()
        return merged

    def _log_levels(self, levels, density, grid):
        """Печатает уровни в лог, только если набор изменился."""
        if not self.log_levels:
            return

        # набор совпал с прошлым — не спамим
        if self._last_logged_levels is not None and \
                len(levels) == len(self._last_logged_levels) and \
                all(abs(a - b) < 1e-9 for a, b in zip(levels, self._last_logged_levels)):
            return

        time_p = datetime.now().strftime('%d.%m %H:%M')
        if not levels:
            print(f'{time_p} LEVELS: не найдено (плотность не дала значимых пиков)')
        else:
            lines = [f'{time_p} LEVELS ({len(levels)} шт.):']
            for p in levels:
                i = np.argmin(np.abs(grid - p))
                lines.append(f'   {p:.5f}  (плотность {density[i]:.4f})')
            # print('\n'.join(lines))  #распечатка всех найденых уровней

        self._last_logged_levels = list(levels)

    def build_levels(self, df, atr):
        prices = df['close'].iloc[-self.lookback:].values
        if len(prices) < 30:
            return []

        kde = gaussian_kde(prices, bw_method=self.bw)
        grid = np.linspace(prices.min(), prices.max(), self.grid_points)
        density = kde(grid)

        med = np.median(density)
        if med <= 0:
            return []

        peaks = []
        for i in range(1, len(grid) - 1):
            if (density[i] > density[i - 1] and
                    density[i] >= density[i + 1] and
                    density[i] > med * self.min_density_frac):
                peaks.append(grid[i])

        peaks.sort()
        filtered = []
        for p in peaks:
            if not filtered or abs(p - filtered[-1]) > self.min_peak_dist_atr * atr:
                filtered.append(p)
            else:
                i_prev = np.argmin(np.abs(grid - filtered[-1]))
                i_cur = np.argmin(np.abs(grid - p))
                if density[i_cur] > density[i_prev]:
                    filtered[-1] = p

        self._log_levels(filtered, density, grid)  # лог — со старыми уровнями и плотностями
        filtered = self.extend_with_round_levels(filtered,
                                            df['close'].iloc[-1])
        self.levels = filtered
        return filtered

    def check_breakout(self, prev_close, close):
        signals = []
        for level in self.levels:
            if prev_close <= level < close:
                signals.append({'level': level, 'type': 'пробой верхнего уровня', 'vector': 1})
            elif prev_close >= level > close:
                signals.append({'level': level, 'type': 'пробой нижнего уровня', 'vector': -1})
        return signals
