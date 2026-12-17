import hyper as hp
from ta.volatility import AverageTrueRange
import ta.trend as trend
import ta.momentum as momentum
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import torch


class Getdata:
    def __init__(self, ukf_m15, ukf_h4, count_m15=1750, count_h4=1550,
                 window=196, drop_head=33, winsor_window=55, device='cuda:0'):
        self.count_m15 = count_m15
        self.count_h4 = count_h4
        self.ukf_m15 = ukf_m15
        self.ukf_h4 = ukf_h4
        self.window = window
        self.drop_head = drop_head
        self.winsor_window = winsor_window
        self.device = device

        self.df_m15 = pd.DataFrame()
        self.buffer_m15 = pd.DataFrame()
        self.df_h4 = pd.DataFrame()
        self.buffer_h4 = pd.DataFrame()
        self.smoothed_df_m15 = pd.DataFrame()
        self.smoothed_df_h4 = pd.DataFrame()

        # Константы пайплайна фичей
        self.ohlc_cols = ['open', 'high', 'low', 'close']
        self.feature_cols = ([f'C{i}_x' for i in range(1, 20)] +
                             [f'C{i}_y' for i in range(1, 20)])

    # ---------- внутренние методы ----------

    def _add_features(self, df_raw, smoothed_df):
        """Считает C1..C19 на копии сглаженного фрейма. Ничего в self не меняет."""
        smoothed_df = smoothed_df.copy()
        df = df_raw.copy()
        if len(smoothed_df) != len(df):
            raise ValueError('Длины df и smoothed_df не совпадают')
            # time переносим из сырого фрейма — всегда выровнены по строкам
        smoothed_df['time'] = df['time'].values
        smoothed_df['hlc'] = (smoothed_df['high_ukf'] +
                              smoothed_df['low_ukf'] +
                              smoothed_df['close_ukf']) / 3
        atr_res = self.atr(df=df, smooth_df=smoothed_df)
        macd_i, signal, hist = self.macd(smooth_df=smoothed_df)
        rsi_v = self.rsi(smooth_df=smoothed_df)

        w = self.winsor_window
        for column in self.ohlc_cols:
            str_in = column + '_ukf'
            str_out = column + '_winsorized'
            lower = smoothed_df[str_in].rolling(window=w).quantile(0.005)
            upper = smoothed_df[str_in].rolling(window=w).quantile(0.995)
            smoothed_df[str_out] = smoothed_df[str_in].clip(lower=lower, upper=upper)

        for i, col in enumerate(self.ohlc_cols):
            smoothed_df[f'C{i + 1}'] = np.log(smoothed_df[col + '_winsorized'] /
                                              smoothed_df[col + '_winsorized'].shift(1))
            smoothed_df[f'C{i + 5}'] = smoothed_df[f'C{i + 1}'].diff()

        cond_close_gt_open = (smoothed_df['close_winsorized'] >
                              smoothed_df['open_winsorized'])
        smoothed_df['C9'] = np.log(smoothed_df['high_winsorized'] /
                                   smoothed_df['close_winsorized']).where(
            cond_close_gt_open,
            np.log(smoothed_df['high_winsorized'] / smoothed_df['open_winsorized']))

        smoothed_df['C10'] = np.log(smoothed_df['open_winsorized'] /
                                    smoothed_df['low_winsorized']).where(
            cond_close_gt_open,
            np.log(smoothed_df['close_winsorized'] / smoothed_df['low_winsorized']))

        smoothed_df['C11'] = np.log(smoothed_df['hlc'] / smoothed_df['hlc'].shift(1))
        smoothed_df['C12'] = np.log(smoothed_df['high_winsorized'] /
                                    smoothed_df['low_winsorized'])
        smoothed_df['C13'] = np.log(smoothed_df['close_winsorized'] /
                                    smoothed_df['open_winsorized'])
        smoothed_df['C14'] = np.log(df['close'] / df['open'].shift(1))
        smoothed_df['C15'] = atr_res.average_true_range()          # ATR
        smoothed_df['C16'] = macd_i                                # MACD
        smoothed_df['C17'] = signal                                # Signal
        smoothed_df['C18'] = hist                                  # Histogram
        smoothed_df['C19'] = rsi_v / 100                           # RSI
        return smoothed_df

    @staticmethod
    def get_data(count_m15, count_h4):
        """Загрузка данных из MT5 или CSV."""
        rates_m15_data = mt5.copy_rates_from_pos(
            hp.symbol,
            mt5.TIMEFRAME_M15,
            1,
            count_m15
            # 1750
            # 19828
        )
        rates_h4_data = mt5.copy_rates_from_pos(
            hp.symbol,
            mt5.TIMEFRAME_H4,
            1,
            count_h4
            # 1550
            # 15000
        )
        source_m15_df = pd.DataFrame(rates_m15_data)
        # source_m15_df.to_csv('live_m15_4')
        source_h4_df = pd.DataFrame(rates_h4_data)
        # source_h4_df.to_csv('live_h4')

        m15 = source_m15_df[['open', 'high', 'low', 'close', 'time']].copy()
        h4 = source_h4_df[['open', 'high', 'low', 'close', 'time']].copy()

        # Округляем все числовые столбцы до 5 знаков
        numeric_cols = ['open', 'high', 'low', 'close']
        m15[numeric_cols] = m15[numeric_cols].round(5)
        h4[numeric_cols] = h4[numeric_cols].round(5)
        # print(df.head())
        # print(f'Длина последовательности m15: {len(m15)} строк \n'
        #       f'Длина последовательности h4: {len(h4)} строк')
        return m15, h4

    @staticmethod
    def atr(df, smooth_df, period=14):
        # Расчёт ATR через библиотеку ta
        return AverageTrueRange(
            high=df['high'],
            low=df['low'],
            close=smooth_df['close_ukf'],
            window=period,
            fillna=False
        )

    @staticmethod
    def atr_buffer(df, period=14):
        # Расчёт ATR через библиотеку ta
        return AverageTrueRange(
            high=df['high'],
            low=df['low'],
            close=df['close'],
            window=period,
            fillna=False
        )

    @staticmethod
    def macd(smooth_df, fast=12, slow=26, signal=9):
        # Стандартные параметры: fast=12, slow=26, signal=9
        macd_result = trend.macd(
            close=smooth_df['close_ukf'],
            window_slow=slow,
            window_fast=fast,
            fillna=False
        )
        # Сигнальная линия (стандартный период = 9)
        signal_line = trend.EMAIndicator(
            close=macd_result,
            window=signal,
            fillna=False
        ).ema_indicator()
        # Гистограмма
        histogram = macd_result - signal_line
        return macd_result, signal_line, histogram

    @staticmethod
    def rsi(smooth_df, period=14):
        # Стандартный период для RSI — 14 баров
        return momentum.rsi(
            close=smooth_df['close_ukf'],
            window=period,
            fillna=False
        )

    def build_input(self):
        """Собирает тензор (1, window, 38) из текущих буферов. Буферы не изменяет."""
        if len(self.smoothed_df_m15) == 0 or len(self.smoothed_df_h4) == 0:
            raise ValueError('Буферы пусты: сначала вызовите prep_inputs()')

        # Фичи — на копиях, self.* остаются нетронутыми
        smooth_m15 = self._add_features(self.buffer_m15, self.smoothed_df_m15)
        smooth_h4 = self._add_features(self.buffer_h4, self.smoothed_df_h4)

        # Отрезаем голову прогрева — локально, буферы не укорачиваем
        smooth_m15 = smooth_m15.iloc[self.drop_head:].reset_index(drop=True)
        smooth_h4 = smooth_h4.iloc[self.drop_head:].reset_index(drop=True)

        col_to_save = ['time'] + [f'C{i}' for i in range(1, 20)]
        df_15 = smooth_m15[col_to_save].copy()
        df_4 = smooth_h4[col_to_save].copy()

        # close_time — время закрытия своего бара (time в unix-секундах)
        df_15['close_time'] = df_15['time'] + 900
        df_4['close_time'] = df_4['time'] + 14400

        # backward: к каждому M15 прилипает последний ЗАКРЫВШИЙСЯ к тому моменту H4
        input_x = pd.merge_asof(
            df_15.sort_values('close_time'),
            df_4.sort_values('close_time'),
            on='close_time',
            direction='backward'
        )

        input_x.drop(columns=['close_time', 'time_y'], inplace=True)
        input_x.rename(columns={'time_x': 'time'}, inplace=True)
        input_x.reset_index(drop=True, inplace=True)

        assert not input_x.isna().any().any(), \
            'NaN в merged-данных: H4-история короче M15 или бары не на сетке'

        n_nan = input_x[self.feature_cols].isna().any(axis=1).sum()
        if n_nan > 0:
            raise ValueError(f'NaN в фичях: {n_nan} строк. Увеличьте прогрев буфера.')

        if len(input_x) < self.window:
            raise ValueError(f'Буфер короче окна: {len(input_x)} < {self.window}')

        # Окно модели: последние window строк, последняя — свежий закрытый бар
        input_x = input_x[-self.window:].drop('time', axis=1).reset_index(drop=True)

        X_input = torch.tensor(input_x.values, dtype=torch.float32)
        X_input = torch.unsqueeze(X_input, dim=0).to(self.device)
        return X_input, self.buffer_m15['close'].iloc[-1]

    # ---------- публичный метод ----------

    def prep_inputs(self):
        """Обновляет буферы свежим баром (или наполняет при первом вызове)."""
        if len(self.buffer_m15) < 1:

            self.df_m15, self.df_h4 = self.get_data(self.count_m15, self.count_h4)
            print('h4 last close:', self.df_h4['close'].iloc[-1], 'bars:', len(self.df_h4))
            self.buffer_m15 = self.df_m15.copy()
            self.buffer_h4 = self.df_h4.copy()
            self.smoothed_df_m15 = self.ukf_m15.apply_to_dataframe(self.buffer_m15)
            self.smoothed_df_h4 = self.ukf_h4.apply_to_dataframe(self.buffer_h4)
        else:
            self.df_m15, self.df_h4 = self.get_data(1, 1)

            if self.buffer_m15['time'].iloc[-1] != self.df_m15['time'].iloc[-1]:
                smooth_df_m15 = self.ukf_m15.apply_to_dataframe(self.df_m15)
                smooth_df_m15['time'] = self.df_m15['time']
                self.buffer_m15 = pd.concat([self.buffer_m15, self.df_m15],
                                            ignore_index=True)
                self.buffer_m15 = self.buffer_m15.iloc[-self.count_m15:].reset_index(drop=True)
                self.smoothed_df_m15 = pd.concat([self.smoothed_df_m15, smooth_df_m15],
                                                 ignore_index=True)
                self.smoothed_df_m15 = self.smoothed_df_m15.iloc[-self.count_m15:].reset_index(drop=True)

            if self.buffer_h4['time'].iloc[-1] != self.df_h4['time'].iloc[-1]:
                smooth_df_h4 = self.ukf_h4.apply_to_dataframe(self.df_h4)
                smooth_df_h4['time'] = self.df_h4['time']
                self.buffer_h4 = pd.concat([self.buffer_h4, self.df_h4],
                                           ignore_index=True)
                self.buffer_h4 = self.buffer_h4.iloc[-self.count_h4:].reset_index(drop=True)
                self.smoothed_df_h4 = pd.concat([self.smoothed_df_h4, smooth_df_h4],
                                                ignore_index=True)
                self.smoothed_df_h4 = self.smoothed_df_h4.iloc[-self.count_h4:].reset_index(drop=True)

        return self.build_input()
