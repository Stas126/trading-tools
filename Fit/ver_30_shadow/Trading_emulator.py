import pandas as pd
import MetaTrader5 as mt5
from collections import namedtuple
from collections import Counter

# ---- именованные типы, эмулирующие объекты MT5 ----
Position = namedtuple('Position', ['ticket', 'time', 'type', 'magic', 'volume',
                                   'price_open', 'symbol', 'profit'])
Tick = namedtuple('Tick', ['time', 'bid', 'ask', 'last'])
SymbolInfo = namedtuple('SymbolInfo', ['name', 'visible', 'point', 'digits',
                                       'trade_stops_level', 'volume_min'])
AccountInfo = namedtuple('AccountInfo', ['balance'])
OrderResult = namedtuple('OrderResult', ['retcode', 'deal', 'order', 'volume',
                                         'price', 'bid', 'ask', 'comment',
                                         'request_id', 'retcode_external', 'request'])
Bar = namedtuple('Bar', ['time', 'open', 'high', 'low', 'close',
                         'tick_volume', 'spread', 'real_volume'])


class TradingEmulator:
    def __init__(self, csv_path, point=0.00001, contract_size=100_000,
                 spread_points=10, initial_balance=10_000,
                 stop_loss=50, take_profit=100):
        df = pd.read_csv(csv_path)
        df.columns = [c.lower().strip() for c in df.columns]
        df['time'] = pd.to_datetime(df['time'])
        self.df = df.sort_values('time').reset_index(drop=True)

        # --- H4 из M15, заранее, только закрытые бары ---
        h4 = (df.assign(h4_time=df['time'].dt.floor('4h'))
                .groupby('h4_time')
                .agg(open=('open', 'first'), high=('high', 'max'),
                     low=('low', 'min'), close=('close', 'last'),
                     tick_volume=('tick_volume', 'sum'))
                .reset_index()
                .rename(columns={'h4_time': 'time'}))
        # первый H4-бар может быть неполным (файл не с границы 4ч) — выбрасываем
        if len(h4) and df['time'].iloc[0] < h4['time'].iloc[0] + pd.Timedelta(hours=4):
            h4 = h4.iloc[1:].reset_index(drop=True)
        h4['close_time'] = h4['time'] + pd.Timedelta(hours=4)
        self.df_h4 = h4
        self.pnl = 0.0
        self.point = point
        self.contract = contract_size
        self.spread = spread_points * point
        self.balance = initial_balance
        self.positions = {}
        self.trades = []
        self._ticket = 2_000_000
        self.i = 0
        # --- РИСК: стоп/тейк в пунктах; None = выключено ---
        self.stop_loss = stop_loss
        self.live_sl = None
        self.take_profit = take_profit

    # ---------- поток данных ----------
    def find_local_extrema(self, df, lookback=20, order=2):
        """
        Ищет ближайшие локальные max/min за последние lookback свечей.
        order: со сколькими соседями слева/справа сравнивается бар
               (order=2 -> экстремум засчитывается, только если он
                выше/ниже двух баров с каждой стороны — отсекает мелкий шум)
        Возвращает (nearest_high, nearest_low) — цены; None, если не нашлось.
        """
        highs = df['high'].values
        lows = df['low'].values
        n = len(df)
        start = max(order, n - lookback)

        nearest_high = None
        nearest_low = None

        # идём от свежих баров к старым — первый найденный и есть ближайший
        for i in range(n - order - 1, start - 1, -1):
            if nearest_high is None:
                seg = highs[i - order:i + order + 1]
                if highs[i] == seg.max() and highs[i] > highs[i - 1] and highs[i] > highs[i + 1]:
                    nearest_high = highs[i]
            if nearest_low is None:
                seg = lows[i - order:i + order + 1]
                if lows[i] == seg.min() and lows[i] < lows[i - 1] and lows[i] < lows[i + 1]:
                    nearest_low = lows[i]
            if nearest_high is not None and nearest_low is not None:
                break

        return nearest_high, nearest_low

    # ---------- исполнение SL/TP ----------

    def adjust_sl(self, new_sl_price):
        """Меняет SL открытой позиции. Движение только в выгодную сторону."""
        if not self.positions:
            print('adjust_sl: позиций нет')
            return
        ticket = next(iter(self.positions))
        pos = self.positions[ticket]
        current_sl = pos['sl']

        if pos['type'] == mt5.POSITION_TYPE_BUY:
            # для buy стоп может двигаться только вверх
            if current_sl is None or new_sl_price > current_sl:
                pos['sl'] = new_sl_price
        else:
            # для sell — только вниз
            if current_sl is None or new_sl_price < current_sl:
                pos['sl'] = new_sl_price

    def check_sl_tp(self):
        if not self.positions:
            return
        row = self.df.iloc[self.i]
        bar_high = float(row['high'])
        bar_low = float(row['low'])
        now = row['time']

        for ticket in list(self.positions):
            pos = self.positions[ticket]
            sl, tp = pos['sl'], pos['tp']

            if pos['type'] == mt5.POSITION_TYPE_BUY:
                # sl/tp — бидовые цены, проверка по чистому high/low
                hit_sl = sl is not None and bar_low <= sl
                hit_tp = tp is not None and bar_high >= tp
                if hit_sl:
                    self._force_close(ticket, sl, now, 'SL')
                elif hit_tp:
                    self._force_close(ticket, tp, now, 'TP')
            else:  # SELL: sl/tp — асковые цены, ask = bid + spread
                hit_sl = sl is not None and bar_high + self.spread >= sl
                hit_tp = tp is not None and bar_low + self.spread <= tp
                if hit_sl:
                    self._force_close(ticket, sl, now, 'SL')
                elif hit_tp:
                    self._force_close(ticket, tp, now, 'TP')

    def _force_close(self, ticket, exit_price, now, reason):
        pos = self.positions.pop(ticket, None)
        if pos is None:
            return
        if pos['type'] == mt5.POSITION_TYPE_BUY:
            pnl = (exit_price - pos['price_open']) * pos['volume'] * self.contract
        else:
            pnl = (pos['price_open'] - exit_price) * pos['volume'] * self.contract

        self.balance += pnl
        self.trades.append({'open_time': pos['time'], 'close_time': now,
                            'type': 'buy' if pos['type'] == mt5.POSITION_TYPE_BUY else 'sell',
                            'entry': pos['price_open'], 'exit': exit_price,
                            'volume': pos['volume'], 'pnl': pnl, 'reason': reason})
        print(f'{now} EMU CLOSE ({reason}) ticket={ticket} @ {exit_price:.5f} '
              f'pnl={pnl:.2f}  balance={self.balance:.2f}')

    def set_bar(self, i):
        """Бот видит мир на момент ЗАКРЫТИЯ бара i.
        Сразу исполняем серверные стопы — раньше любых решений стратегии."""
        self.i = i
        self.check_sl_tp()

    def summary(self):
        t = self.trades
        if not t:
            print(f'Сделок нет. Баланс: {self.balance:.2f}')
            return

        pnls = [tr['pnl'] for tr in t]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = gross_win / gross_loss if gross_loss > 0 else float('inf')

        # максимальная просадка по кривой баланса (по ходу сделок, не задом наперёд)
        eq, peak, max_dd = self.balance, self.balance, 0.0
        for p in pnls:
            eq += p
            peak = max(peak, eq)
            max_dd = max(max_dd, peak - eq)

        # максимальная серия убытков
        streak, worst = 0, 0
        for p in pnls:
            streak = streak + 1 if p <= 0 else 0
            worst = max(worst, streak)

        # разбивка выходов по причинам (SL/TP/close)
        reasons = Counter(tr.get('reason', '?') for tr in t)
        reason_s = ', '.join(f'{k}={v}' for k, v in reasons.most_common())

        # средний результат в разрезе причин
        by_reason = {}
        for tr in t:
            by_reason.setdefault(tr.get('reason', '?'), []).append(tr['pnl'])
        lines = [f'{r}: n={len(v)}, pnl={sum(v):+.2f}' for r, v in by_reason.items()]

        print('=' * 50)
        print(f'Сделок:          {len(t)}')
        print(f'Прибыльных:      {len(wins)} ({len(wins) / len(t) * 100:.1f}%)')
        print(f'Убыточных:       {len(losses)}')
        print(f'Выходы:          {reason_s}')
        for ln in lines:
            print(f'   {ln}')
        print(f'Итоговый PnL:    {sum(pnls):+.2f}  (баланс {self.balance:.2f})')
        print(f'Средняя сделка:  {sum(pnls) / len(t):+.2f}')
        print(f'Profit Factor:   {profit_factor:.2f}')
        print(f'Макс. просадка:  {max_dd:.2f}')
        print(f'Макс. серия лося: {worst}')
        print('=' * 50)

    def symbol_info(self, symbol):
        return SymbolInfo(name=symbol, visible=True, point=self.point,
                          digits=5, trade_stops_level=0, volume_min=0.01)

    def symbol_info_tick(self, symbol):
        row = self.df.iloc[self.i]
        bid = float(row['close'])
        return Tick(time=int(row['time'].timestamp()),
                    bid=bid, ask=bid + self.spread, last=0.0)

    def account_info(self):
        return AccountInfo(balance=self.balance)

    @staticmethod
    def _slice(bars, start_pos, count):
        # эмулятор всегда отдаёт только закрытые бары: «формирующийся» бар
        # (позиция 0 в живом MT5) в данных отсутствует, поэтому start_pos
        # сдвигает конец на start_pos - 1, а не на start_pos
        end = len(bars) - (start_pos - 1)
        start = end - count
        if start < 0:
            return None
        return bars[start:end]

    @staticmethod
    def _to_bars(chunk):
        return [Bar(int(t.timestamp()), float(o), float(h), float(l),
                    float(c), int(v), 0, 0)
                for t, o, h, l, c, v in zip(chunk['time'], chunk['open'],
                                            chunk['high'], chunk['low'],
                                            chunk['close'], chunk['tick_volume'])]

    def copy_rates_from_pos(self, symbol, timeframe, start_pos, count):
        if timeframe == mt5.TIMEFRAME_M15:
            # бары 0..i закрыты; start_pos=1 в живом MT5 отрезал бы формирующийся
            # бар i+1 — здесь его просто нет, поэтому срез даёт ровно то же
            chunk = self.df.iloc[:self.i + 1]
            return self._slice(self._to_bars(chunk), start_pos, count)

        if timeframe == mt5.TIMEFRAME_H4:
            # доступны только H4, закрывшиеся к моменту бара self.i
            now = self.df['time'].iloc[self.i]
            chunk = self.df_h4[self.df_h4['close_time'] <= now]
            return self._slice(self._to_bars(chunk), start_pos, count)

        raise ValueError(f'Таймфрейм {timeframe} не поддержан в эмуляторе')

    # ---------- позиции и ордера ----------
    def positions_get(self, symbol=None):
        out = []
        for p in self.positions.values():
            if symbol is not None and p['symbol'] != symbol:
                continue
            out.append(Position(ticket=p['ticket'], time=p['time'],
                                type=p['type'], magic=p['magic'],
                                volume=p['volume'], price_open=p['price_open'],
                                symbol=p['symbol'],
                                profit=self._profit(p)))
        return out

    def _profit(self, p):
        close = float(self.df['close'].iloc[self.i])
        if p['type'] == mt5.POSITION_TYPE_BUY:
            d = close - p['price_open']                    # вход уже с запасом на спред
        else:                                              # SELL: закроется по ask
            d = p['price_open'] - (close + self.spread)
        return d * p['volume'] * self.contract

    @staticmethod
    def _ret(ticket, price):
        return OrderResult(retcode=10009, deal=ticket, order=ticket,
                           volume=0.01, price=price, bid=price, ask=price,
                           comment='emu ok', request_id=0,
                           retcode_external=0, request=None)

    def order_send(self, request):
        now = self.df['time'].iloc[self.i]
        close = float(self.df['close'].iloc[self.i])
        rtype = request.get('type')
        volume = request.get('volume', 0.01)
        symbol = request.get('symbol', '')

        if request.get('action') != mt5.TRADE_ACTION_DEAL:
            return {'retcode': 10013, 'comment': 'неизвестный action'}

        # --- ЗАКРЫТИЕ: приоритет над открытием ---
        pos_ticket = request.get('position')
        if pos_ticket is not None:
            pos = self.positions.get(pos_ticket)
            if pos is None:
                return self._ret(request.get('order', 0), 0)

            if rtype == mt5.ORDER_TYPE_BUY:  # закрытие шорта покупкой
                exit_price = close + self.spread
                pnl = (pos['price_open'] - exit_price) * pos['volume'] * self.contract
            elif rtype == mt5.ORDER_TYPE_SELL:  # закрытие лонга продажей
                exit_price = close
                pnl = (exit_price - pos['price_open']) * pos['volume'] * self.contract
            else:
                return {'retcode': 10013, 'comment': 'неверный тип закрытия'}

            self.balance += pnl
            self.pnl = pnl
            self.trades.append({'open_time': pos['time'], 'close_time': now,
                                'type': 'buy' if pos['type'] == mt5.POSITION_TYPE_BUY else 'sell',
                                'entry': pos['price_open'], 'exit': exit_price,
                                'volume': pos['volume'], 'pnl': pnl, 'reason': 'close'})
            self.positions.pop(pos_ticket, None)
            print(f'{now} EMU CLOSE (close) ticket={pos_ticket} @ {exit_price:.5f} '
                  f'pnl={pnl:.2f}  balance={self.balance:.2f}')
            return self._ret(pos_ticket, exit_price)

        # --- ОТКРЫТИЕ ---
        if rtype == mt5.ORDER_TYPE_BUY:
            price, ptype = close + self.spread, mt5.POSITION_TYPE_BUY
        elif rtype == mt5.ORDER_TYPE_SELL:
            price, ptype = close, mt5.POSITION_TYPE_SELL
        else:
            return {'retcode': 10013, 'comment': 'неверный тип ордера'}

        # --- SL/TP по умолчанию: пункты -> цены от фактического входа ---
        sl = tp = None
        if self.stop_loss is not None:
            sl = price - self.stop_loss * self.point if ptype == mt5.POSITION_TYPE_BUY \
                else price + self.stop_loss * self.point
            self.live_sl = sl
        if self.take_profit is not None:
            tp = price + self.take_profit * self.point if ptype == mt5.POSITION_TYPE_BUY \
                else price - self.take_profit * self.point

        ticket = self._ticket;
        self._ticket += 1
        self.positions[ticket] = {
            'ticket': ticket, 'symbol': symbol, 'type': ptype,
            'volume': volume, 'price_open': price, 'time': now,
            'magic': request.get('magic', 0),
            'sl': request.get('sl', sl),  # уровни из request главнее
            'tp': request.get('tp', tp),
        }
        kind = 'BUY ' if rtype == mt5.ORDER_TYPE_BUY else 'SELL'
        sl_s = f'{sl:.5f}' if sl is not None else '-'
        tp_s = f'{tp:.5f}' if tp is not None else '-'
        print(f'{now} EMU {kind} {symbol} {volume} @ {price:.5f} sl={sl_s} tp={tp_s}, ticket={ticket}')
        return self._ret(ticket, price)


def install_emulator(csv_path, **kwargs):
    emu = TradingEmulator(csv_path, **kwargs)
    mt5.copy_rates_from_pos = emu.copy_rates_from_pos
    mt5.positions_get = emu.positions_get
    mt5.order_send = emu.order_send
    mt5.symbol_info = emu.symbol_info
    mt5.symbol_info_tick = emu.symbol_info_tick
    mt5.account_info = emu.account_info
    return emu
