from datetime import datetime
import pandas as pd
import numpy as np

class BreakoutDetector:
    """Ищет ближайшие локальные экстремумы (по одному сверху и снизу
    в окне lookback свечей) и сигнализирует о пробое уровня ценой close."""

    def __init__(self, lookback=20, order=2, log_levels=True):
        self.lookback = lookback
        self.order = order
        self.levels = []
        self.log_levels = log_levels

    def build_levels(self, df, atr):
        highs = df['high'].values
        lows = df['low'].values
        n = len(df)
        if n < 30:
            self.levels = []
            return []

        min_gap = 2 * atr

        pending = {}  # предварительные уровни: {'high': ..., 'low': ...}
        filled = []  # порядок заполнения слотов — нужен, чтобы знать, кого сбрасывать

        # окно — ПОСЛЕДНИЕ 30 баров массива; обход от СВЕЖИХ к СТАРЫМ
        win = 30
        stop = max(self.order, n - win)  # левая граница окна (включительно)
        for i in range(n - self.order - 1, stop - 1, -1):
            # --- максимум: проверяем на каждом баре, независимо от минимума ---
            seg_h = highs[i - self.order:i + self.order + 1]
            if (highs[i] == seg_h.max()
                    and highs[i] - highs[i + 1] > 0.00003  # сосед справа ниже на 3+
                    and highs[i] - highs[i - 1] > 0.00003):  # сосед слева ниже на 3+
                if 'high' not in pending:
                    pending['high'] = highs[i]
                    filled.append('high')

            # --- минимум: симметрично, тот же бар ---
            seg_l = lows[i - self.order:i + self.order + 1]
            if (lows[i] == seg_l.min()
                    and lows[i + 1] - lows[i] > 0.00003  # сосед справа выше на 3+
                    and lows[i - 1] - lows[i] > 0.00003):  # сосед слева выше на 3+
                if 'low' not in pending:
                    pending['low'] = lows[i]
                    filled.append('low')

            # --- на каждом шаге сверяем пару ---
            if 'high' in pending and 'low' in pending:
                if pending['high'] - pending['low'] >= min_gap:
                    break  # пара валидна — стоп
                del pending[filled[0]]  # конфликт: сбрасываем более СВЕЖИЙ уровень
                filled.pop(0)

        # --- вывод уровней прямо из метода ---
        time_t = df['time'].iloc[-1] if 'time' in df.columns else df.index[-1]
        if isinstance(time_t, (int, float, np.integer, np.floating)):
            time_p = pd.to_datetime(time_t, unit='s')
        else:
            time_p = pd.to_datetime(time_t)

        level_min = pending.get('low')  # число или None
        level_max = pending.get('high')  # число или None
        return (level_min, level_max), time_p

    def _log_levels(self, levels):
        """Печатает уровни на каждом пересчёте — без кэша и сравнений."""
        if not self.log_levels:
            return
        time_p = datetime.now().strftime('%d.%m %H:%M')
        if not levels:
            print(f'{time_p} LEVELS: не найдено (в окне {self.lookback} свечей экстремумов нет)')
        else:
            print(f'{time_p} LEVELS: ' + ', '.join(f'{p:.5f}' for p in levels))

    def check_breakout(self, prev_close, close, min_break=0.0):
        signals = []
        if not self.levels:
            return signals

        for level in self.levels:
            if prev_close < level < close - min_break:
                signals.append({'level': level,
                                'type': 'пробой верхнего уровня',
                                'vector': 1})
            elif prev_close > level > close + min_break:
                signals.append({'level': level,
                                'type': 'пробой нижнего уровня',
                                'vector': -1})
        return signals

