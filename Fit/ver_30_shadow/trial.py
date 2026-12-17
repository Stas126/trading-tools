import hyper as hp
import MetaTrader5 as mt5
from datetime import datetime
import torch
import numpy as np
from tcnmod import TCNTrader
from ukf import FinancialUKF
import time
from Get_data import Getdata
from Breakout_detector import BreakoutDetector
import math

CHECKPOINT_1 = r'Sell/checkpoint_tcn_accdir_71797_sharpe_29.pth'
CHECKPOINT_2 = r'Sell/checkpoint_tcn_accdir_71864_sharpe_29.pth'
CHECKPOINT_3 = r'Sell/checkpoint_tcn_accdir_71997_sharpe_29.pth'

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
    ukf_filter_m15.fit(meas_noise=2e-02, process_noise=4)
    load_ukf_weights(ukf_filter_m15, 'Input/ukf_m15_weights.npz')
    print('Веса для 15-минутного UKF загружены!')

    # Создаём экземпляр фильтра для h4
    ukf_filter_h4 = FinancialUKF()
    ukf_filter_h4.fit(meas_noise=1e-03, process_noise=3)
    load_ukf_weights(ukf_filter_h4, 'Input/ukf_h4_weights.npz')
    print('Веса для 4-часового UKF загружены!')
    if not mt5.initialize(login=hp.login, server=hp.server, password=hp.password):
        print(f'initialize() failed, error code = {mt5.last_error()}')
    else:
        detector = BreakoutDetector()
        Inputs = Getdata (
            ukf_filter_m15,
            ukf_filter_h4,
            1750,
            1550,
            196,
            33,
            winsor_window=55,
            device='cuda:0'
        )
        last_processed_time = None
        last_predict = 0.0
        last_close = None
        vector = 0
        check_positions_on_start(magic=234000)
        while True:
            # Смотрим свежий бар, ничего пока не трогая
            df_m15, _ = Inputs.get_data(1, 1)
            current_time = df_m15['time'].iloc[-1]

            if current_time == last_processed_time:
                time.sleep(1)
                continue

            # Сбрасываем vector в начале каждого бара!
            # иначе на баре без пробоя останется вектор с прошлого раза
            vector = None

            X_input, last_close_price = Inputs.prep_inputs()

            if not Inputs.buffer_m15.index.equals(Inputs.smoothed_df_m15.index):
                common_idx = Inputs.buffer_m15.index.intersection(Inputs.smoothed_df_m15.index)
                df_sync = Inputs.buffer_m15.loc[common_idx]
                smooth_sync = Inputs.smoothed_df_m15.loc[common_idx]
            else:
                df_sync = Inputs.buffer_m15

            atr_series = Inputs.atr_buffer(df_sync, period=14).average_true_range()
            atr_now = atr_series.iloc[-1]

            # === Заморозка уровней ===
            pos = get_position_direction(hp.symbol, magic=234000)

            if pos is None:
                detector.build_levels(Inputs.buffer_m15, atr_now)  # позиций нет — обновляем
            # позиция есть — detector.levels остаются прежними, ничего не делаем

            close_now = Inputs.buffer_m15['close'].iloc[-1]
            if last_close is not None:
                for sig in detector.check_breakout(last_close, close_now):
                    print(f"{time_s()} {sig['type']} @ {sig['level']:.5f}, close={close_now:.5f}")
                    vector = sig['vector']
            last_close = close_now

            with torch.no_grad():
                preds = [m(X_input).item() for m in models]
            pred = np.mean(preds)

            # Закрытие по встречному пробою (уровни заморожены — сравнение корректно)
            if ((vector == 1 and pos == 'sell') or
                    (vector == -1 and pos == 'buy')):
                close_position()

            # Вход — только когда позиций нет
            if vector == 1 and pred > 0.2 and pos is None:
                set_buy(0.01)
            elif vector == -1 and pred < -0.2 and pos is None:
                set_sell(0.01)

            price_from_future = last_close_price * np.exp(pred * 0.00086205)
            print(f'{time_s()} Рейтинг паттерна: {pred:.6f}  Дельта: {pred - last_predict:.3f}  '
                  f'Последняя цена close: {last_close_price}  '
                  f'Следующая цена через пять баров: {price_from_future:.5f}')

            last_processed_time = current_time
            last_predict = pred
            time.sleep(1)
