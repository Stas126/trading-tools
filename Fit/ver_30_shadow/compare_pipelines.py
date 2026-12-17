import numpy as np
import pandas as pd
import time as time_mod
import torch
import ta.trend as trend
import ta.momentum as momentum
from ta.volatility import AverageTrueRange
from ukf import FinancialUKF

# ============================================================
# КОНФИГУРАЦИЯ — подставьте свои пути и константы
# ============================================================
RAW_M15_PATH = 'live_m15'      # ПОЛНОЕ сырье M15 за весь период датасета
RAW_H4_PATH  = 'live_h4'       # полное сырье H4
DATASET_PATH = 'Input/x_pnl_t.npy'     # (19600, 196, 38)

OHLC = ['open', 'high', 'low', 'close']

# Константы live-пайплайна (зафиксированы ранее)
HISTORY_M15 = 700      # глубина live-буфера M15
HISTORY_H4  = 700      # глубина live-буфера H4
WARMUP      = 400      # разогрев UKF/индикаторов
WINDOW      = 196      # длина окна модели
DROP_HEAD   = 33       # сколько строк срезается после прогрева
C14_IDX     = 13       # индекс колонки C14_x в последней оси (C1..C19 -> 0..18)
LABEL_HORIZON = 5      # сколько баров будущего нужно для разметки y

STEP        = 64       # проверять каждое 16-е окно (64 — быстрый тест)
PARTIAL_EVERY = 50     # автосохранение результатов каждые N окон

# --- ПОДКЛЮЧЕНИЕ ВАШЕГО ПАЙПЛАЙНА ------------------------------
# Раскомментируйте/импортируйте реальные объекты из вашего кода:
# from live_pipeline import prep_inputs, make_ukf_m15, make_ukf_h4
#
# Если UKF-объекты НЕ хранят состояние между вызовами prep_inputs —
# создайте их один раз здесь:
# ukf_m15 = make_ukf_m15()
# ukf_h4  = make_ukf_h4()
#
# Если ХРАНЯТ состояние — пересоздавайте внутри цикла (см. пометку ниже).
# ============================================================

BUF_LEN_M15 = HISTORY_M15 + WINDOW + DROP_HEAD   # полная длина M15-буфера: 929
COLS = [f'C{i}_x' for i in range(1, 20)] + [f'C{i}_y' for i in range(1, 20)]

def prep_inputs(ddf_m15, ddf_h4, ukf_m15, ukf_h4, window=196, drop_head=33):
    """
    Готовит входной тензор для модели из сырых M15/H4 баров.

    Параметры
    ---------
    ddf_m15, ddf_h4 : DataFrame
        Сырые бары с колонками time, open, high, low, close.
        ТОЛЬКО ЗАКРЫТЫЕ бары, отсортированы по времени хронологически.
        Глубина истории должна покрывать прогрев: WARMUP + drop_head + 1.
    ukf_m15, ukf_h4 : FinancialUKF
        Инициализированные фильтры (fit уже вызван).
    window : int
        Длина окна модели (последние `window` строк уходят в тензор).
    drop_head : int
        Сколько баров отрезать от головы после расчёта фичей
        (тот же отступ, что использовался при генерации train-датасета).

    Возвращает
    ----------
    X_input : torch.Tensor формы (1, window, 38)
    """
    WARMUP_M15 = 400    # прогрев M15: UKF + winsorize(55) + MACD(12,26,9) + RSI
    WARMUP_H4 = 400     # прогрев H4; при медленной конвергенции UKF — увеличить,
                        # точное значение калибруется parity-тестом

    assert len(ddf_m15) >= WARMUP_M15 + drop_head + 1, \
        f"M15: нужно >= {WARMUP_M15 + drop_head + 1} баров, пришло {len(ddf_m15)}"
    assert len(ddf_h4) >= WARMUP_H4 + drop_head + 1, \
        f"H4: нужно >= {WARMUP_H4 + drop_head + 1} баров, пришло {len(ddf_h4)}"

    # --- UKF-сглаживание ---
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

    # --- Фичи на обоих таймфреймах ---
    windows_size_for_winsorized = 55
    columns_for_winsorized = ['open', 'high', 'low', 'close']
    w = [(ddf_m15, smoothed_df_m15, '_m15'), (ddf_h4, smoothed_df_h4, '_h4')]
    atr_res, macd_res, rsi_res = {}, {}, {}

    for df, smoothed_df, suffix in w:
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
        smoothed_df['C15'] = atr_res[suffix].average_true_range()   # ATR
        smoothed_df['C16'] = macd_res['macd' + suffix]              # MACD
        smoothed_df['C17'] = macd_res['signal' + suffix]            # Signal
        smoothed_df['C18'] = macd_res['hist' + suffix]              # Histogram
        smoothed_df['C19'] = rsi_res[suffix] / 100                  # RSI

    # --- Отрезаем голову прогрева, хвост не трогаем ---
    # На вход приходят только закрытые бары, последняя строка валидна
    # и попадает в окно модели как самый свежий бар.
    smoothed_df_m15 = smoothed_df_m15.iloc[drop_head:].reset_index(drop=True)
    smoothed_df_h4 = smoothed_df_h4.iloc[drop_head:].reset_index(drop=True)

    col_to_save = ['time'] + [f'C{i + 1}' for i in range(19)]
    df_15 = smoothed_df_m15[col_to_save].copy()
    df_4 = smoothed_df_h4[col_to_save].copy()

    # close_time — время закрытия СВОЕГО бара для каждой строки.
    # Данные содержат только закрытые бары, поэтому time + период всегда валиден.
    df_15['close_time'] = df_15['time'] + 900       # время закрытия M15-бара
    df_4['close_time'] = df_4['time'] + 14400       # время закрытия H4-бара

    # --- Стыковка M15 и H4 ---
    # backward: к каждому M15 прилипает последний H4, ЗАКРЫВШИЙСЯ к моменту close M15
    input_x = pd.merge_asof(
        df_15.sort_values('close_time'),
        df_4.sort_values('close_time'),
        on='close_time',
        direction='backward'
    )

    input_x.drop(columns=['close_time', 'time_y'], inplace=True)
    input_x.rename(columns={'time_x': 'time'}, inplace=True)
    input_x.reset_index(drop=True, inplace=True)

    # ffill не нужен: backward-merge_asof обязан дать значение каждому M15.
    # NaN здесь — реальная ошибка выравнивания, пусть падает loudly.
    assert not input_x.isna().any().any(), \
        "NaN в merged-данных: H4-история короче M15 или бары не на сетке"

    # После merge_asof фичи получили суффиксы: C1_x..C19_x (M15), C1_y..C19_y (H4)
    feature_cols = [f'C{i}_x' for i in range(1, 20)] + [f'C{i}_y' for i in range(1, 20)]

    # NaN от shift/rolling на голове — недогретые индикаторы, в буфер не допускаем
    n_nan = input_x[feature_cols].isna().any(axis=1).sum()
    if n_nan > 0:
        raise ValueError(f"NaN в фичях: {n_nan} строк. "
                         f"Увеличьте WARMUP_M15 (сейчас {WARMUP_M15})")

    if len(input_x) < window:
        raise ValueError(f"Буфер короче окна: {len(input_x)} < {window}")

    # Окно модели: последние `window` строк, последняя — самый свежий закрытый бар
    input_x = input_x[-window:].drop('time', axis=1).reset_index(drop=True)

    X_input = torch.tensor(input_x.values, dtype=torch.float)
    X_input = torch.unsqueeze(X_input, dim=0).to(device = "cuda:0")
    return X_input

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

def load_raw():
    """Загрузка сырья с сортировкой по времени (гарантия порядка 0..N-1)."""
    df_m15 = pd.read_csv(RAW_M15_PATH)
    df_h4 = pd.read_csv(RAW_H4_PATH)
    for df, name in [(df_m15, 'M15'), (df_h4, 'H4')]:
        if df['time'].dtype == np.float64:
            df['time'] = df['time'].astype(np.int64)
        df.sort_values('time', inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df_m15, df_h4

def align_windows_to_raw(df_raw, dataset):
    """Находит, какому бару сырья заканчивается каждое окно датасета.

    Отпечаток — C14_x = log(close_t / open_{t-1}): считается из сырых
    баров и почти не повторяется. Калибруем последние окна, определяем
    шаг и экстраполируем назад по всей длине датасета.
    """
    n_windows = dataset.shape[0]
    c14_raw = np.log(df_raw['close'].to_numpy() /
                     df_raw['open'].shift(1).to_numpy())

    end_pos = np.full(n_windows, -1, dtype=np.int64)

    # 1) калибруем последние 5 окон (отпечаток надежен на свежих барах)
    calib_idx = list(range(n_windows - 1, max(n_windows - 5, -1), -1))
    for k in calib_idx:
        target = dataset[k, -1, C14_IDX]              # C14_x последней строки окна
        hits = np.where(np.abs(c14_raw - target) < 1e-9)[0]
        if len(hits) == 1:
            end_pos[k] = hits[0]

    known = [k for k in calib_idx if end_pos[k] >= 0]
    assert len(known) >= 2, \
        "не удалось откалибровать хотя бы 2 окна по C14 — проверьте сырье/датасет"

    # 2) шаг окон: разность end_pos в ВОЗРАСТАЮЩЕМ порядке окон
    known_sorted = sorted(known)
    strides = np.diff([end_pos[k] for k in known_sorted])
    window_stride = int(np.median(strides))
    if not np.all(strides == window_stride):
        print(f"ПРЕДУПРЕЖДЕНИЕ: шаг окон неоднороден: {strides}")

    # 3) экстраполяция: чем старее окно, тем меньше end_pos
    k_ref, pos_ref = known_sorted[-1], end_pos[known_sorted[-1]]
    for k in range(n_windows):
        end_pos[k] = pos_ref - (n_windows - 1 - k) * window_stride

    print(f"окна: {n_windows}, шаг окон: {window_stride} баров M15, "
          f"последнее окно кончается на баре {pos_ref}")
    print(f"самое старое окно кончается на баре {end_pos[0]}; "
          f"окон с достаточным буфером: "
          f"{(end_pos >= BUF_LEN_M15 - 1).sum()} из {n_windows}")
    return end_pos, window_stride

def build_h4_buffer(df_h4, t_end):
    """Все закрытые H4 до закрытия последнего M15-бара окна."""
    mask = (df_h4['time'].to_numpy() + 14400) <= t_end + 900
    return df_h4[mask].tail(HISTORY_H4).copy().reset_index(drop=True)

def run_rollback():
    df_m15, df_h4 = load_raw()
    dataset = np.load(DATASET_PATH)
    n_windows = dataset.shape[0]

    # Создаём экземпляр фильтра для m15
    ukf_m15 = FinancialUKF()
    ukf_m15.fit(meas_noise=2e-02, process_noise=4)

    #     Создаём экземпляр фильтра для h4
    ukf_h4 = FinancialUKF()
    ukf_h4.fit(meas_noise=1e-03, process_noise=3)
    end_pos, window_stride = align_windows_to_raw(df_m15, dataset)

    results = []
    k_list = list(range(n_windows - 1, -1, -STEP))
    print(f"\nбудет проверено окон: {len(k_list)}")

    t_start = time_mod.time()
    for i, k in enumerate(k_list):
        ep = end_pos[k]

        # окно должно целиком помещаться в сырье: полный буфер 929 баров
        if ep < BUF_LEN_M15 - 1 or ep >= len(df_m15):
            results.append({'win': k, 'status': 'not enough history',
                            'max_diff': np.nan, 'max_x': np.nan, 'max_y': np.nan})
            continue

        buffer_m15 = df_m15.iloc[ep - BUF_LEN_M15 + 1: ep + 1] \
                           .copy().reset_index(drop=True)
        t_end = buffer_m15['time'].iloc[-1]
        buffer_h4 = build_h4_buffer(df_h4, t_end)

        try:
            # --- ВАЖНО: если ukf_m15/ukf_h4 хранят состояние между вызовами
            # prep_inputs — пересоздавайте их на каждой итерации здесь:
            # ukf_m15 = make_ukf_m15(); ukf_h4 = make_ukf_h4()

            X = prep_inputs(buffer_m15, buffer_h4,
                            ukf_m15, ukf_h4,
                            window=WINDOW, drop_head=DROP_HEAD)
        except (AssertionError, ValueError, KeyError) as e:
            results.append({'win': k, 'status': f'ERR: {str(e)[:60]}',
                            'max_diff': np.nan, 'max_x': np.nan, 'max_y': np.nan})
            continue

        arr = X.squeeze(0).cpu().numpy()
        diff = np.abs(arr - dataset[k])
        if k == 19599:  # одноразовая диагностика
            d19 = diff[:, 18]  # колонка C19_x (C1..C19 -> индекс 18)
            print("C19_x по строкам окна (каждая 10-я):")
            for r in range(0, WINDOW, 10):
                print(f"  строка {r:3d}: |d| = {d19[r]:.3e}")
            print(f"  строка {WINDOW - 1}: |d| = {d19[-1]:.3e}")
        for j, c in enumerate(COLS):
            m = diff[:, j].max()
            if m > 1e-8:
                print(f"{c:8s} max|d| = {m:.3e}")
        col_max = pd.Series(diff.max(axis=0), index=COLS)

        top = col_max.sort_values(ascending=False).head(3)

        results.append({
            'win': k,
            'end_pos': ep,
            'status': 'ok',
            'max_diff': diff.max(),
            'max_x': col_max[[c for c in COLS if c.endswith('_x')]].max(),
            'max_y': col_max[[c for c in COLS if c.endswith('_y')]].max(),
            'top1_col': top.index[0], 'top1_val': top.iloc[0],
            'top2_col': top.index[1], 'top2_val': top.iloc[1],
            'top3_col': top.index[2], 'top3_val': top.iloc[2],
        })

        # автосохранение, чтобы краш не съел 35 минут
        if (i + 1) % PARTIAL_EVERY == 0:
            pd.DataFrame(results).to_csv('parity_rollback_partial.csv', index=False)
            el = time_mod.time() - t_start
            print(f"  [{i + 1}/{len(k_list)}] окон, {el:.0f} c — промежуточный файл сохранён")

    res = pd.DataFrame(results)
    ok = res[res['status'] == 'ok']
    err = res[res['status'] != 'ok']

    print("\n===== ИТОГ ПРОКАТКИ =====")
    print(f"окон проверено: {len(ok)}, ошибок/пропусков: {len(err)}")
    if len(ok):
        print(f"max |Delta| по всем окнам:      {ok['max_diff'].max():.3e}")
        print(f"медиана max |Delta|:            {ok['max_diff'].median():.3e}")
        print(f"макс. дельта по _x:             {ok['max_x'].max():.3e}")
        print(f"макс. дельта по _y:             {ok['max_y'].max():.3e}")

        # окна-рекордсмены по расхождению
        bad = ok.sort_values('max_diff', ascending=False).head(10)
        print("\nхудшие окна:")
        print(bad[['win', 'end_pos', 'max_diff', 'max_x', 'max_y']]
              .to_string(index=False))

    if len(err):
        print("\nошибки (первые 10):")
        print(err.head(10).to_string(index=False))

    res.to_csv('parity_rollback_results.csv', index=False)
    print("\nполная таблица сохранена в parity_rollback_results.csv")
    # ---- БЫСТРАЯ ДИАГНОСТИКА: профиль C19/C15 ----
    CHECK_WINDOWS = [19599, 19407, 18895]
    CHECK_COLS    = {'C19_x': 18, 'C19_y': 37, 'C15_x': 14, 'C15_y': 33}

    for k in CHECK_WINDOWS:
        ep = int(end_pos[k])
        buffer_m15 = df_m15.iloc[ep - BUF_LEN_M15 + 1: ep + 1].copy().reset_index(drop=True)
        buffer_h4 = build_h4_buffer(df_h4, buffer_m15['time'].iloc[-1])

        X = prep_inputs(buffer_m15, buffer_h4, ukf_m15, ukf_h4,
                        window=WINDOW, drop_head=DROP_HEAD)
        arr = X.squeeze(0).cpu().numpy()
        diff = np.abs(arr - dataset[k])

        print(f"\n=== окно {k}, конечный бар {ep} ===")
        for name, j in CHECK_COLS.items():
            d = diff[:, j]
            samples = ', '.join(f"r{r}={d[r]:.1e}" for r in range(0, WINDOW, 28))
            print(f"  {name:6s}: {samples} ... r{WINDOW-1}={d[-1]:.1e}  (max {d.max():.1e})")

    return res


if __name__ == '__main__':
    results = run_rollback()

