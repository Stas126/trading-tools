import MetaTrader5 as mt5
import pandas as pd

mt5.initialize()

r = mt5.copy_rates_from_pos('EURUSDrfd', mt5.TIMEFRAME_M15, 1, 30000)
if r is None or len(r) == 0:
    print('История не отдалась:', mt5.last_error())
    raise SystemExit(1)

df = pd.DataFrame(r)
df['time'] = pd.to_datetime(df['time'], unit='s')
df.to_csv('Input/emulator_dataset.csv', index=False)
print(f'Баров: {len(df)}, период: {df["time"].iloc[0]} → {df["time"].iloc[-1]}')

mt5.shutdown()