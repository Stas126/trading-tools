import MetaTrader5 as mt5
import hyper as hp
from Trading_emulator import install_emulator

emu = install_emulator('Input/emulator_dataset.csv')
emu.set_bar(1749)

info = mt5.symbol_info(hp.symbol)
tick = mt5.symbol_info_tick(hp.symbol)
print('symbol_info:', info)
print('tick:      ', tick)
print('позиции до:', mt5.positions_get())

point = info.point
price = tick.bid                      # SELL открывается по bid
request = {
    "action": mt5.TRADE_ACTION_DEAL,
    "symbol": hp.symbol,
    "volume": 0.01,
    "type": mt5.ORDER_TYPE_SELL,
    "price": price,
    "sl": price + hp.stop_out_sell * point,
    "deviation": 10,
    "magic": 234000,
    "comment": "test open",
    "type_time": mt5.ORDER_TIME_GTC,
    "type_filling": mt5.ORDER_FILLING_FOK,
}
result = mt5.order_send(request)
print('result:    ', result)
print('retcode:   ', result.retcode, '(DONE =', mt5.TRADE_RETCODE_DONE, ')')
print('позиции после:', mt5.positions_get())

# --- сдвигаемся на 10 баров вперёд и закрываем вручную ---
emu.set_bar(1759)
tick = mt5.symbol_info_tick(hp.symbol)
pos = mt5.positions_get(hp.symbol)[0]
close_request = {
    "action": mt5.TRADE_ACTION_DEAL,
    "symbol": hp.symbol,
    "volume": pos.volume,
    "type": mt5.ORDER_TYPE_BUY,       # противоположное направление
    "position": pos.ticket,
    "price": tick.ask,
    "deviation": 10,
    "magic": 234000,
    "comment": "test close",
    "type_time": mt5.ORDER_TIME_GTC,
    "type_filling": mt5.ORDER_FILLING_FOK,
}
res = mt5.order_send(close_request)
print('close result:', res)
print(emu.summary())
