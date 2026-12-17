import numpy as np
import pandas as pd
import hyper as hp
import MetaTrader5 as mt5
from datetime import datetime
import torch
import numpy as np
from tcnmod import TCNTrader
from ukf import FinancialUKF
import time
from Get_data_e import Getdata
from Breakout_detector_1 import BreakoutDetector
import math

CHECKPOINT_1 = r'Sell/checkpoint_tcn_accdir_71797_sharpe_29.pth'
CHECKPOINT_2 = r'Sell/checkpoint_tcn_accdir_71864_sharpe_29.pth'
CHECKPOINT_3 = r'Sell/checkpoint_tcn_accdir_71997_sharpe_29.pth'
EMULATION = True

def check_positions_on_start(magic=234000):
    """При запуске бота проверяет, не остались ли позиции с прошлого раза."""
    positions = mt5.positions_get() or []          # без symbol — по всем инструментам
    mine = [p for p in positions if p.magic == magic]

    if not mine:
        print(f'{time_s()} Старт: открытых позиций с magic={magic} нет')
        return None

    for p in mine:
        side = 'BUY' if p.type == mt5.POSITION_TYPE_BUY else 'SELL'
        print(f'{time_s()} Старт: найдена открытая позиция {side} {p.symbol} '
              f'{p.volume} lots @ {p.price_open:.5f}, ticket={p.ticket}, '
              f'profit={p.profit:.2f}')
    return mine

def get_position_direction(symbol, magic=234000):
    """Возвращает направление позиции: 'buy', 'sell' или None, если позиции нет."""
    positions = mt5.positions_get(symbol=symbol) or []
    for pos in positions:
        if pos.magic == magic:
            if pos.type == mt5.POSITION_TYPE_BUY:
                return 'buy'
            if pos.type == mt5.POSITION_TYPE_SELL:
                return 'sell'
    return None

def get_my_position(symbol):
    """Возвращает нашу позицию (с magic=234000) по символу или None, если нет."""
    positions = mt5.positions_get(symbol=symbol) or []
    for pos in positions:
        if pos.magic == 234000:
            return pos
    return None

def set_buy(lot):
    # Ровно одна позиция в любом направлении — если она есть, не входим
    if get_my_position(hp.symbol) is not None:
        return

    symbol_info = mt5.symbol_info(hp.symbol)
    if symbol_info is None:
        print(hp.symbol, "not found")
        return
    if not symbol_info.visible:
        if not mt5.symbol_select(hp.symbol, True):
            print(f"symbol_select({hp.symbol}) failed")
            return

    tick = mt5.symbol_info_tick(hp.symbol)
    if tick is None:
        print("нет тика по", hp.symbol)
        return

    point = symbol_info.point
    price = tick.ask                                  # BUY — по ask
    deviation = 10

    # Стоп не ближе минимального отступа брокера
    stops_level = symbol_info.trade_stops_level * point
    if hp.stop_out_buy * point <= stops_level:
        print(f"SL ближе допустимого отступа ({stops_level:.5f}), вход пропущен")
        return

    buy_request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": hp.symbol,
        "volume": lot,
        "type": mt5.ORDER_TYPE_BUY,
        "price": price,
        "sl": price - hp.stop_out_buy * point,        # SL ниже цены для BUY
        # "tp": price + hp.profit_b * point,
        "deviation": deviation,
        "magic": 234000,
        "comment": "python script open",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }

    result = mt5.order_send(buy_request)
    if result is None:
        print("order_send None, last_error:", mt5.last_error())
        return

    time_p = datetime.now().strftime('%d.%m %H:%M')
    print(f'{time_p} BUY {hp.symbol} {lot} lots @ {price}, dev={deviation}')

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print("order_send failed, retcode =", result.retcode)
        result_dict = result._asdict()
        for field, value in result_dict.items():
            print(f"   {field}={value}")
            if field == "request":
                for k, v in value._asdict().items():
                    print(f"       traderequest: {k}={v}")
        return

    print("   opened, POSITION_TICKET =", result.order)

def set_sell(lot):
    # Ровно одна позиция в любом направлении — если она есть, не входим
    if get_my_position(hp.symbol) is not None:
        return

    symbol_info = mt5.symbol_info(hp.symbol)
    if symbol_info is None:
        print(hp.symbol, "not found")
        return
    if not symbol_info.visible:
        if not mt5.symbol_select(hp.symbol, True):
            print(f"symbol_select({hp.symbol}) failed")
            return

    tick = mt5.symbol_info_tick(hp.symbol)
    if tick is None:
        print("нет тика по", hp.symbol)
        return

    point = symbol_info.point
    price = tick.bid                                  # SELL — по bid
    deviation = 10

    # Стоп не ближе минимального отступа брокера
    stops_level = symbol_info.trade_stops_level * point
    if hp.stop_out_sell * point <= stops_level:
        print(f"SL ближе допустимого отступа ({stops_level:.5f}), вход пропущен")
        return

    sell_request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": hp.symbol,
        "volume": lot,
        "type": mt5.ORDER_TYPE_SELL,
        "price": price,
        "sl": price + hp.stop_out_sell * point,       # SL выше цены для SELL
        # "tp": price - hp.profit_s * point,
        "deviation": deviation,
        "magic": 234000,
        "comment": "python script open",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }

    result = mt5.order_send(sell_request)
    if result is None:
        print("order_send None, last_error:", mt5.last_error())
        return

    time_p = datetime.now().strftime('%d.%m %H:%M')
    print(f'{time_p} SELL {hp.symbol} {lot} lots @ {price}, dev={deviation}')

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"order_send failed, retcode = {result.retcode}")
        result_dict = result._asdict()
        for field, value in result_dict.items():
            print(f"   {field}={value}")
            if field == "request":
                for k, v in value._asdict().items():
                    print(f"       traderequest: {k}={v}")
        return

    print("   opened, POSITION_TICKET =", result.order)

def close_position():
    """Закрывает нашу позицию по символу (любого направления)."""
    positions = mt5.positions_get(symbol=hp.symbol) or []
    for pos in positions:
        if pos.magic != 234000:
            continue

        is_buy = (pos.type == mt5.POSITION_TYPE_BUY)
        tick = mt5.symbol_info_tick(hp.symbol)
        if tick is None:
            print('нет тика, закрытие отложено')
            return False

        close_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": hp.symbol,
            "volume": pos.volume,
            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,  # противоположный
            "position": pos.ticket,        # <-- указываем, какую позицию закрываем
            "price": tick.bid if is_buy else tick.ask,
            "deviation": 10,
            "magic": 234000,
            "comment": "python script close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }

        for attempt in range(3):           # максимум 3 попытки
            result = mt5.order_send(close_request)
            if result is None:
                print(f'close attempt {attempt}: order_send None, '
                      f'last_error: {mt5.last_error()}')
            elif result.retcode == mt5.TRADE_RETCODE_DONE:
                time_p = datetime.now().strftime('%d.%m %H:%M')
                print(f'{time_p} position {pos.ticket} closed, '
                      f'deal = {result.deal}')
                return True
            else:
                print(f'close attempt {attempt} failed, retcode = '
                      f'{result.retcode}')
                # при 10030 (filling) можно сменить тип исполнения и повторить
            time.sleep(0.5)

        print(f'не удалось закрыть позицию {pos.ticket} за 3 попытки')
        return False

    return True   # позиций нет — считать закрытой

def set_lot_f():
    account_info = mt5.account_info()
    return 0.01 * math.floor(account_info.balance / 5000)

def load_ukf_weights(ukf_filter, path):
    w = np.load(path)
    ukf_filter.ukf.x = w['state']          # restore state
    ukf_filter.ukf.P = w['covariance']     # restore covariance
    ukf_filter.ukf.R = w['R']              # restore R
    ukf_filter.ukf.Q = w['Q']              # restore Q
    return ukf_filter

def time_s():
    time_epoch_end = time.time()
    end_time_object = datetime.fromtimestamp(time_epoch_end)
    # 2. Форматируем его в строку ЧЧ:ММ:СC
    formatted_end_time = end_time_object.strftime("%H:%M:%S")
    return formatted_end_time

def should_close_by_candle(pos_direction, df_m15, pos_open_time):
    """True, если последний ЗАКРЫТЫЙ бар против позиции.
    Бар открытия не учитывается: вход произошёл по его закрытию."""
    bar = df_m15.iloc[-1]
    if _as_ts(bar['time']) <= _as_ts(pos_open_time):
        return False
    if pos_direction == 'buy':
        return bar['close'] <= bar['open']
    if pos_direction == 'sell':
        return bar['close'] >= bar['open']
    return False

def _as_ts(t):
    """Приводит время любого происхождения к pd.Timestamp."""
    if isinstance(t, pd.Timestamp):
        return t
    if isinstance(t, (int, float, np.integer, np.floating)):
        return pd.Timestamp(t, unit='s')      # unix-секунды (формат MT5)
    return pd.Timestamp(t)

def z(a):
    a = np.asarray(a, dtype=float)
    return (a - np.nanmean(a)) / np.nanstd(a)

if __name__ == "__main__":
    if EMULATION:
        from Trading_emulator import install_emulator

        emu = install_emulator('Input/emulator_dataset.csv',
                               stop_loss=30, take_profit=None)   # None = выключить
    else:
        mt5.initialize()
        check_positions_on_start(234000)
    res = True
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    checkpoints = [CHECKPOINT_1, CHECKPOINT_2, CHECKPOINT_3]
    models = []

    for cp in checkpoints:
        m = TCNTrader().to(device).eval()
        state = torch.load(cp, weights_only=False)
        m.load_state_dict(state["model_state_dict"])
        models.append(m)

    print('Веса моделей загружены!')

    ukf_filter_m15 = FinancialUKF()
    ukf_filter_m15.fit(meas_noise=2e-02, process_noise=4)
    load_ukf_weights(ukf_filter_m15, 'Input/ukf_m15_weights.npz')
    print('Веса для 15-минутного UKF загружены!')

    ukf_filter_h4 = FinancialUKF()
    ukf_filter_h4.fit(meas_noise=1e-03, process_noise=3)
    load_ukf_weights(ukf_filter_h4, 'Input/ukf_h4_weights.npz')
    print('Веса для 4-часового UKF загружены!')

    detector = BreakoutDetector()
    Inputs = Getdata(
        ukf_filter_m15,
        ukf_filter_h4,
        1750,
        1550,
        196,
        33,
        winsor_window=55,
        device='cuda:0'
    )
    trade = 10
    watcher = 0
    last_atr = 0.0
    last_processed_time = None
    last_close = None
    check_positions_on_start(magic=234000)
    M15_NEED, H4_NEED = 1750, 1550
    start_i = None
    for i in range(0, len(emu.df), 50):
        emu.set_bar(i)
        m15 = emu.copy_rates_from_pos(hp.symbol, mt5.TIMEFRAME_M15, 1, M15_NEED)
        h4 = emu.copy_rates_from_pos(hp.symbol, mt5.TIMEFRAME_H4, 1, H4_NEED)
        if (m15 is not None and h4 is not None
                and len(m15) >= M15_NEED and len(h4) >= H4_NEED):
            start_i = i
            break

    if start_i is None:
        raise SystemExit('Датасет слишком короткий: не хватает истории для прогрева')

    last_pnl = f_b = f_s = 1

    for i in range(start_i + 1, len(emu.df)):
        emu.set_bar(i)      # внутри: check_sl_tp() — стопы отработали ДО стратегии

        if last_pnl < 0:
            if last_pos == 'buy':
                f_b = 0
                f_s = 1
            if last_pos == 'sell':
                f_s = 0
                f_b = 1

        pos = get_position_direction(hp.symbol, magic=234000)
        if pos is not None:
            open_pos = mt5.positions_get(symbol=hp.symbol)[0]
            open_price = open_pos.price_open

        if pos == 'buy' and close_now - open_price >= 0.00015:
            emu.adjust_sl(open_price + 0.00001)

        if pos == 'sell' and open_price - close_now >= 0.00015:
            emu.adjust_sl(open_price - 0.00001)

        if i % 100 == 0:
            n = len(emu.trades)
            last = emu.trades[-1]['pnl'] if n else 0.0
            print(f'[{i}/{len(emu.df)}] сделок: {n}, '
                  f'баланс: {emu.balance:.2f}, последняя: {last:+.2f}')

        # полный пересбор данных и признаков на новом баре — как в живом 1.py
        Inputs.prep_inputs()

        df_m15, _ = Inputs.get_data(1, 1)
        current_time = df_m15['time'].iloc[-1]
        if current_time == last_processed_time:
            continue

        vector = None

        X_input, last_close_price = Inputs.prep_inputs()

        X_input = X_input.squeeze(0).cpu().detach().numpy()
        signal = z(-X_input[7]) + z(-X_input[10]) + z(X_input[26])

        if not Inputs.buffer_m15.index.equals(Inputs.smoothed_df_m15.index):
            common_idx = Inputs.buffer_m15.index.intersection(Inputs.smoothed_df_m15.index)
            df_sync = Inputs.buffer_m15.loc[common_idx]
            smooth_sync = Inputs.smoothed_df_m15.loc[common_idx]
        else:
            df_sync = Inputs.buffer_m15

        atr_series = Inputs.atr_buffer(df_sync, period=14).average_true_range()
        atr_now = atr_series.iloc[-1]

        # === Уровни: пересчёт на КАЖДОМ баре, без заморозки ===

        # Позицию читаем ПОСЛЕ set_bar: стоп мог её уже закрыть
        pos = get_position_direction(hp.symbol, magic=234000)

        # === Выход по цвету бара ===
        # if pos is not None:
        #     open_pos = mt5.positions_get(symbol=hp.symbol)[0]
        #     if should_close_by_candle(pos, Inputs.buffer_m15, open_pos.time):
        #         print(f'{time_s()} выход по цвету бара ({pos})')
        #         close_position()
        #         pos = None  # позиция закрыта — можно войти заново этим же баром

        close_now = Inputs.buffer_m15['close'].iloc[-1]

        (level_min, level_max), time_l = detector.build_levels(Inputs.buffer_m15, atr_now)
        # print(f'{time_l}  level_min: {level_min}, level_max: {level_max}, текущая цена: {close_now}  ATR = {atr_now:.5f}')


        if last_close is not None:
            # for sig in detector.check_breakout(last_close, close_now):
            #     print(f"{time_s()} {sig['type']} @ {sig['level']:.5f}, close={close_now:.5f}")
            #     vector = sig['vector']
            detector.build_levels(Inputs.buffer_m15, atr_now)


        # with torch.no_grad():
        #     preds = [m(X_input).item() for m in models]
        # pred = np.mean(preds)
        print(f'SIGNAL: {signal[-1]:.2f}')

        if level_max is not None and close_now > level_max:
            level_min = level_max
            level_max = None
        elif level_min is not None and close_now < level_min:
            level_max = level_min
            level_min = None
        print(
            f'{time_l}  level_min: {level_min}, level_max: {level_max}, текущая цена: {close_now}  ATR = {atr_now:.5f} last ATR = {last_atr}')

        # Вход — только когда позиций нет. SL/TP проставит эмулятор сам,
        # в request их передавать не нужно

        if (atr_now - last_atr) < abs(0.00001):
            watcher = 1
        if watcher == 1 and atr_now > last_atr:
            print('                                                                         время торговать')
            trade = 1
        elif watcher == 1 and atr_now < last_atr:
            print('                                                                         время заканчивать')
            watcher = 0
            trade = 0

        if Inputs.smoothed_df_h4['close_ukf'].iloc[-2]<Inputs.smoothed_df_h4['close_ukf'].iloc[-1]:
            print('                                                       по H4 - вверх')
            H4 = 1
        else:
            print('                                                       по H4 - вниз')
            H4 = -1
        if Inputs.smoothed_df_m15['close_ukf'].iloc[-2] < Inputs.smoothed_df_m15['close_ukf'].iloc[-1]:
            print('                                                       по m15 - вверх')
            M15 = 1
        else:
            print('                                                       по m15 - вниз')
            M15 = -1

        if trade == 1:
            print('Я тут')
            if M15 == 1 and H4 == 1:
                set_buy(0.01)
            elif M15 == -1 and H4 == -1:
                set_sell(0.01)
        elif watcher == 0:
            close_position()


        # price_from_future = last_close_price * np.exp(pred * 0.00086205)
        last_atr = atr_now
        last_close = close_now
        last_processed_time = current_time
        last_pos = pos
        last_pnl = emu.pnl
        if level_min is not None:
            last_level_min = level_min
        if level_max is not None:
            last_level_max = level_max


