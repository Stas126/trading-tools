import pandas as pd
import numpy as np
from ta.volatility import AverageTrueRange
import ta.trend as trend
import ta.momentum as momentum
from ukf import FinancialUKF

INPUT_M15 = r'Input/eurusd_m15_dataset.csv'
INPUT_H4 = r'Input/eurusd_h4_dataset.csv'

# look for OUTPUT-files in end script


def atr(df, smooth_df, period=14):
    # Расчёт ATR через библиотеку ta
    return AverageTrueRange(
        high=df['high'],
        low=df['low'],
        close=smooth_df['close_ukf'],
        window=period,
        fillna=False
    )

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

def rsi(smooth_df, period=14):
    # Стандартный период для RSI — 14 баров
    return momentum.rsi(
        close=smooth_df['close_ukf'],
        window=period,
        fillna=False
    )

def get_data(filename):
        rate = pd.read_csv(filename)
        return rate

def save_ukf_weights(ukf_filter, path):
    np.savez(path,
             state=ukf_filter.ukf.x,          # вектор состояния [15]
             covariance=ukf_filter.ukf.P,     # P [15x15]
             R=ukf_filter.ukf.R,              # R [4x4]
             Q=ukf_filter.ukf.Q,              # Q [15x15]
             meas_noise=ukf_filter.ukf.R[0, 0],  # для справки
             process_noise=ukf_filter.ukf.Q[0, 0])  # для справки

def load_ukf_weights(ukf_filter, path):
    w = np.load(path)
    ukf_filter.ukf.x = w['state']          # restore state
    ukf_filter.ukf.P = w['covariance']     # restore covariance
    ukf_filter.ukf.R = w['R']              # restore R
    ukf_filter.ukf.Q = w['Q']              # restore Q
    return ukf_filter

if __name__ == "__main__":

    df_m15 = get_data(INPUT_M15)
    df_h4 = get_data(INPUT_H4)

    # Создаём экземпляр фильтра для m15
    ukf_filter_m15 = FinancialUKF()
    ukf_filter_m15.fit(meas_noise=2e-02, process_noise=4)
    load_ukf_weights(ukf_filter_m15, 'Input/ukf_m15_weights.npz')
    print('Веса для 15-минутного UFK загружены!')
    smoothed_df_m15 = ukf_filter_m15.apply_to_dataframe(df_m15)
    # save_ukf_weights(ukf_filter_m15, 'ukf_m15_weights.npz')
    # smoothed_df['time'] = pd.to_datetime(df['time'], unit='s')
    smoothed_df_m15['time'] = df_m15['time']
    smoothed_df_m15['hlc'] = (smoothed_df_m15['close_ukf'] +
                             smoothed_df_m15['high_ukf'] +
                             smoothed_df_m15['low_ukf']) / 3

    # Создаём экземпляр фильтра для h4
    ukf_filter_h4 = FinancialUKF()
    ukf_filter_h4.fit(meas_noise=1e-03, process_noise=3)
    load_ukf_weights(ukf_filter_h4, 'Input/ukf_h4_weights.npz')
    print('Веса для 4-часового UFK загружены!')
    smoothed_df_h4 = ukf_filter_h4.apply_to_dataframe(df_h4)
    # save_ukf_weights(ukf_filter_h4, 'ukf_h4_weights.npz')
    # smoothed_df['time'] = pd.to_datetime(df['time'], unit='s')
    # sys.exit(0)
    
    smoothed_df_h4['time'] = df_h4['time']
    smoothed_df_h4['hlc'] = (smoothed_df_h4['close_ukf'] +
                             smoothed_df_h4['high_ukf'] +
                             smoothed_df_h4['low_ukf']) / 3

    windows_size_for_winsorized = 55
    columns_for_winsorized = ['open', 'high', 'low', 'close']
    w = [(df_m15, smoothed_df_m15, '_m15'), (df_h4, smoothed_df_h4, '_h4')]
    atr_res = {}
    macd_res = {}
    rsi_res = {}
    for df, smoothed_df, suffix in w:
        # опционально: проверка длин и индексов
        if len(smoothed_df) != len(df):
            print(f"Внимание: длины df и smoothed_df не совпадают для {suffix}")
        atr_res[suffix] = atr(df=df, smooth_df=smoothed_df)
        macd_i, signal, hist = macd(smooth_df=smoothed_df)
        macd_res['macd' + suffix] = macd_i
        macd_res['signal' + suffix] = signal
        macd_res['hist' + suffix] = hist
        rsi_res[suffix] = rsi(smooth_df=smoothed_df)

        for column in columns_for_winsorized:
            str_in = column + '_ukf'
            str_out = column + '_winsorized'
            lower = smoothed_df[str_in].rolling(window=windows_size_for_winsorized).quantile(0.005)
            upper = smoothed_df[str_in].rolling(window=windows_size_for_winsorized).quantile(0.995)
            smoothed_df[str_out] = smoothed_df[str_in].clip(lower=lower, upper=upper)

        for i, col in enumerate(columns_for_winsorized):
            smoothed_df[f'C{i + 1}'] = np.log(smoothed_df[col + '_winsorized'] /
                                              smoothed_df[col + '_winsorized'].shift(1))
            smoothed_df[f'C{i + 5}'] = smoothed_df[f'C{i + 1}'].diff()

        cond_close_gt_open = smoothed_df["close_winsorized"] > smoothed_df["open_winsorized"]
        temp_c9 = np.log(smoothed_df["high_winsorized"] / smoothed_df["close_winsorized"])
        smoothed_df["C9"] = temp_c9.where(cond_close_gt_open,
                                          np.log(smoothed_df["high_winsorized"] /
                                                 smoothed_df["open_winsorized"]))

        temp_c10 = np.log(smoothed_df["open_winsorized"] / smoothed_df["low_winsorized"])
        smoothed_df["C10"] = temp_c10.where(cond_close_gt_open,
                                          np.log(smoothed_df["close_winsorized"] /
                                                 smoothed_df["low_winsorized"]))

        smoothed_df['C11'] = np.log(smoothed_df['hlc']/smoothed_df['hlc'].shift(1))
        smoothed_df['C12'] = np.log(smoothed_df['high_winsorized'] / smoothed_df['low_winsorized'])
        smoothed_df['C13'] = np.log(smoothed_df['close_winsorized'] / smoothed_df['open_winsorized'])
        smoothed_df['C14'] = np.log(df['close'] / df['open'].shift(1))
        smoothed_df['C15'] = atr_res[suffix].average_true_range() # ATR
        smoothed_df['C16'] = macd_res['macd' + suffix]            # MACD
        smoothed_df['C17'] = macd_res['signal' + suffix]          # Signal
        smoothed_df['C18'] = macd_res['hist' + suffix]            # Histogram
        smoothed_df['C19'] = rsi_res[suffix]/100                  # RSI
        smoothed_df = smoothed_df.iloc[33:, :].reset_index(drop=True)  # Делаем отступ для разогрева фильтра

        col_to_save = ['time', 'hlc']
        for i in range(19):
            col_to_save.append(f'C{i + 1}')
        smoothed_df.to_csv(f'Input/ln_data{suffix}.csv', index=False, columns=col_to_save)
        smoothed_df.to_csv(f'Input/ln_data{suffix}_full.csv', index=False )