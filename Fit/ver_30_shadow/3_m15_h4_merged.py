import pandas as pd

DATA_M15 = r'Input/ln_data_m15.csv'
DATA_H4 = r'Input/ln_data_h4.csv'
OUTPUT = r'Input/merged_dataset_m15_h4.csv'   # новый файл, старый не трогаем

def get_data(a, b):
    df_a = pd.read_csv(a)
    df_b = pd.read_csv(b)
    df_b.drop(columns='hlc', inplace=True)
    return df_a, df_b

if __name__ == "__main__":
    df_m15, df_h4 = get_data(DATA_M15, DATA_H4)

    # Времена ЗАКРЫТИЯ баров: решение принимается в момент close M15,
    # поэтому доступны только H4-бары, закрывшиеся не позже этого момента
    df_m15['close_time'] = df_m15['time'] + 900      # 15 минут
    df_h4['close_time'] = df_h4['time'] + 14400      # 4 часа

    # backward: к каждому M15 прилипает последний H4, ЗАКРЫВШИЙСЯ к моменту close M15
    merged_df = pd.merge_asof(
        df_m15.sort_values('close_time'),
        df_h4.sort_values('close_time'),
        on='close_time',
        direction='backward'
    )

    # Убираем служебную колонку и время открытия H4 (теперь оно не совпадает с M15)
    merged_df.drop(columns=['close_time', 'time_y'], inplace=True)
    merged_df.rename(columns={'time_x': 'time'}, inplace=True)

    merged_df.dropna(inplace=True)          # головы, где ещё нет закрытого H4, отрезаем
    merged_df.reset_index(drop=True, inplace=True)

    merged_df.to_csv(OUTPUT, index=False)
    print(f'{merged_df.head()}\n'
          f'Длина: {len(merged_df)} строк. Записано.')
