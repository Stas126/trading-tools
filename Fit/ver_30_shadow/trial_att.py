import MetaTrader5 as mt5
from datetime import datetime
import torch
import pandas as pd
import numpy as np
import hyper as hp
from ta.volatility import AverageTrueRange
import ta.trend as trend
import ta.momentum as momentum
from tcnmod import TCNTrader
from ukf import FinancialUKF
import time



CHECKPOINT_1 = r'Sell/checkpoint_tcn_accdir_71797_sharpe_29.pth'
CHECKPOINT_2 = r'Sell/checkpoint_tcn_accdir_71864_sharpe_29.pth'
CHECKPOINT_3 = r'Sell/checkpoint_tcn_accdir_71997_sharpe_29.pth'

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

def load_ukf_weights(ukf_filter, path):
    w = np.load(path)
    ukf_filter.ukf.x = w['state']          # restore state
    ukf_filter.ukf.P = w['covariance']     # restore covariance
    ukf_filter.ukf.R = w['R']              # restore R
    ukf_filter.ukf.Q = w['Q']              # restore Q
    return ukf_filter

def get_data():
    """Загрузка данных из MT5 или CSV."""

    if not mt5.initialize(login=hp.login, server=hp.server, password=hp.password):
        print(f'initialize() failed, error code = {mt5.last_error()}')
    else:
        rates_m15_data = mt5.copy_rates_from_pos(
            hp.symbol,
            mt5.TIMEFRAME_M15,
            1,
            245
        )
        rates_h4_data = mt5.copy_rates_from_pos(
            hp.symbol,
            mt5.TIMEFRAME_H4,
            1,
            49
        )
        source_m15_df = pd.DataFrame(rates_m15_data)
        source_h4_df = pd.DataFrame(rates_h4_data)

        m15 = source_m15_df[['open', 'high', 'low', 'close', 'time']].copy()
        h4 = source_h4_df[['open', 'high', 'low', 'close', 'time']].copy()

        # Округляем все числовые столбцы до 5 знаков
        numeric_cols = ['open', 'high', 'low', 'close']
        m15[numeric_cols] = m15[numeric_cols].round(5)
        h4[numeric_cols] = h4[numeric_cols].round(5)
        # print(df.head())
        # print(f'Длина последовательности m15: {len(m15)} строк \n'
        #       f'Длина последовательности h4: {len(h4)} строк')
        mt5.shutdown()
    return m15, h4

def prep_inputs(ddf_m15, ddf_h4, ukf_m15, ukf_h4):
    smoothed_df_m15 = ukf_m15.apply_to_dataframe(ddf_m15)
    smoothed_df_m15['time'] = ddf_m15['time']
    smoothed_df_m15['hlc'] = (smoothed_df_m15['close_ukf'] +
                              smoothed_df_m15['high_ukf'] +
                              smoothed_df_m15['low_ukf']) / 3


    smoothed_df_h4 = ukf_h4.apply_to_dataframe(ddf_h4)
    smoothed_df_h4['time'] = ddf_h4['time']
    smoothed_df_h4['hlc'] = (smoothed_df_h4['close_ukf'] +
                             smoothed_df_h4['high_ukf'] +
                             smoothed_df_h4['low_ukf']) / 3
    windows_size_for_winsorized = 55
    columns_for_winsorized = ['open', 'high', 'low', 'close']
    w = [(ddf_m15, smoothed_df_m15, '_m15'), (ddf_h4, smoothed_df_h4, '_h4')]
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

        smoothed_df['C11'] = np.log(smoothed_df['hlc'] / smoothed_df['hlc'].shift(1))
        smoothed_df['C12'] = np.log(smoothed_df['high_winsorized'] / smoothed_df['low_winsorized'])
        smoothed_df['C13'] = np.log(smoothed_df['close_winsorized'] / smoothed_df['open_winsorized'])
        smoothed_df['C14'] = np.log(df['close'] / df['open'].shift(1))
        smoothed_df['C15'] = atr_res[suffix].average_true_range()  # ATR
        smoothed_df['C16'] = macd_res['macd' + suffix]  # MACD
        smoothed_df['C17'] = macd_res['signal' + suffix]  # Signal
        smoothed_df['C18'] = macd_res['hist' + suffix]  # Histogram
        smoothed_df['C19'] = rsi_res[suffix] / 100  # RSI
    smoothed_df_m15 = smoothed_df_m15[33:].reset_index(drop=True)
    smoothed_df_h4 = smoothed_df_h4[33:].reset_index(drop=True)

    col_to_save = ['time']
    for i in range(19):
        col_to_save.append(f'C{i + 1}')
    df_15 = smoothed_df_m15[col_to_save]
    df_4 = smoothed_df_h4[col_to_save]
    # соединяем датафреймы
    input_x = pd.merge(df_15, df_4, left_on='time', right_on='time', how='left')

    h4_cols = [c for c in input_x.columns if c.endswith('_y')]
    # print(h4_cols)
    input_x[h4_cols] = input_x[h4_cols].ffill()
    # mer = input_x[:-196].reset_index(drop=True)
    input_x = input_x[-196:].drop('time', axis=1).reset_index(drop=True)
    X_input = torch.tensor(input_x.values, dtype=torch.float)
    X_input = torch.unsqueeze(X_input, dim=0).to(device)
    return X_input

def time_s():
    time_epoch_end = time.time()
    end_time_object = datetime.fromtimestamp(time_epoch_end)
    # 2. Форматируем его в строку ЧЧ:ММ:СC
    formatted_end_time = end_time_object.strftime("%H:%M:%S")
    return formatted_end_time


if __name__ == "__main__":
    res = True
    # Создаем экземпляр модели
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    checkpoints = [CHECKPOINT_1, CHECKPOINT_2, CHECKPOINT_3]
    models = []

    for cp in checkpoints:
        m = TCNTrader().to(device).eval()
        state = torch.load(cp, weights_only=False)
        m.load_state_dict(state["model_state_dict"])
        models.append(m)

    print('Веса моделей загружены!')

    # Создаём экземпляр фильтра для m15
    ukf_filter_m15 = FinancialUKF()
    load_ukf_weights(ukf_filter_m15, 'ukf_m15_weights.npz')
    print('Веса для 15-минутного UFK загружены!')
    # Создаём экземпляр фильтра для h4
    ukf_filter_h4 = FinancialUKF()
    load_ukf_weights(ukf_filter_h4, 'ukf_h4_weights.npz')
    print('Веса для 4-часового UFK загружены!')

    while True:
        if True: #(datetime.now().minute == 1 or datetime.now().minute == 16 or
            # datetime.now().minute == 31 or datetime.now().minute == 46) and not res:
            res = True
        # elif ((datetime.now().minute == 0 or datetime.now().minute == 15 or
        #        datetime.now().minute == 30 or datetime.now().minute == 45) and
        #     datetime.now().second > 5 and res):
        #     res = False

            df_m15, df_h4 = get_data()
            X_input = prep_inputs(df_m15, df_h4, ukf_filter_m15, ukf_filter_h4)
            X_np = X_input.cpu().detach().numpy()
            np.save('live.npy', X_np)
            print('Окно сохранено.')
            with torch.no_grad():
                preds = [m(X_input).item() for m in models]
                pred = np.mean(preds)
            price_from_future = df_m15['close'].iloc[244] * np.exp(pred * 0.00086205)
            print(f'Последняя цена close: {df_m15['close'].iloc[244]}')
            time_p = time_s()
            for p in preds:
                print(f'{time_p}: {p:.6f}')
            print(pred)
            print(f'{time_p} {pred:.6f} Следующая цена через пять баров'
                  f': {price_from_future:.5f}')
            time.sleep(1)
            exit (0)
