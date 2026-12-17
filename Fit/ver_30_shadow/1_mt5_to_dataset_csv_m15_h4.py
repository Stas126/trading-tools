import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
import hyper as hp

OUTPUT_FILENAME_1 = 'Input/eurusd_m15_dataset.csv'
OUTPUT_FILENAME_2 = 'Input/eurusd_h4_dataset.csv'

def get_data(time_of_start, time_of_end):
    """Загрузка данных из MT5 или CSV."""
    from_date = datetime.strptime(time_of_start, '%Y.%m.%d %H:%M:%S')
    to_date = datetime.strptime(time_of_end, '%Y.%m.%d %H:%M:%S')

    # Коррекция таймзоны терминала (+5 часов) и захват данных с запасом
    time_of_start_adj = from_date + timedelta(hours=5) - timedelta(days=6)
    time_of_end_adj = to_date + timedelta(hours=5)

    if not mt5.initialize(login=hp.login, server=hp.server, password=hp.password):
        print(f'initialize() failed, error code = {mt5.last_error()}')

    else:
        rates_data = mt5.copy_rates_from_pos(
            hp.symbol,
            mt5.TIMEFRAME_M15,
            1,
            19833
        )
        rates_h4_data = mt5.copy_rates_from_pos(
            hp.symbol,
            mt5.TIMEFRAME_H4,
            1,
            15000
        )
        # rates_data = mt5.copy_rates_range(
        #     hp.symbol, mt5.TIMEFRAME_M15, time_of_start_adj, time_of_end_adj
        # )
        # rates_h4_data = mt5.copy_rates_range(
        #     hp.symbol, mt5.TIMEFRAME_H4, time_of_start_adj, time_of_end_adj
        # )
        source_m15_df = pd.DataFrame(rates_data)
        source_m15_df.to_csv('data_15')
        source_h4_df = pd.DataFrame(rates_h4_data)

        df_m15 = source_m15_df[['open', 'high', 'low', 'close', 'time']].copy()
        df_h4 = source_h4_df[['open', 'high', 'low', 'close', 'time']].copy()

        # Округляем все числовые столбцы до 5 знаков
        numeric_cols = ['open', 'high', 'low', 'close']
        df_m15[numeric_cols] = df_m15[numeric_cols].round(5)
        df_h4[numeric_cols] = df_h4[numeric_cols].round(5)
        # print(df.head())
        print(f'Длина последовательности m15: {len(df_m15)} строк \n'
              f'Длина последовательности h4: {len(df_h4)} строк')
        df_m15.to_csv(OUTPUT_FILENAME_1, index=False)
        df_h4.to_csv(OUTPUT_FILENAME_2, index=False)

        print(f'Записано!')
        mt5.shutdown()

if __name__ == "__main__":
    start_time = '2026.05.01 00:00:00'
    end_time   = '2026.11.30 23:59:59'
    # start_time = '2026.11.01 00:00:00'
    # end_time = '2026.11.30 23:59:59'
    get_data(start_time, end_time)