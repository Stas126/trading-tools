import numpy as np
import pandas as pd
from filterpy.kalman import UnscentedKalmanFilter as ukf
from filterpy.kalman import MerweScaledSigmaPoints


class FinancialUKF:
    """
    Полноценный Unscented Kalman Filter для OHLC данных.

    Состояние x (dim_x=15):
        [p_open, v_open, a_open,
         p_high, v_high, a_high,
         p_low, v_low, a_low,
         p_close, v_close, a_close,
         pad_0, pad_1, pad_2]
    """

    def __init__(self, dt_seconds = 1):
        self.dt = dt_seconds / 3600.0

        n_dim_state = 15
        n_dim_z = 4

        points = MerweScaledSigmaPoints(
            n=n_dim_state, alpha=0.1, beta=2.0, kappa=-1
        )

        self.ukf = ukf(dim_x=n_dim_state, dim_z=n_dim_z, dt=self.dt,
                       fx=self.state_transition, hx=self.measurement_function,
                       points=points)

        # Описание структуры вектора состояния для универсального парсинга
        self._state_schema = [
            ("open", 0), ("high", 3), ("low", 6), ("close", 9)
        ]

    @staticmethod
    def _create_initial_state(row):
        state = []
        for col in ["open", "high", "low", "close"]:
            price = row[col]
            state.extend([price, 0.0, 0.0])
        state.extend([0., 0., 0.])
        return np.array(state[:15], dtype=np.float64)

    @staticmethod
    def state_transition(x, dt):
        new_x = np.copy(x)
        drag_coeff = 0.001

        for i in range(0, 12, 3):
            p, v, a = x[i], x[i + 1], x[i + 2]
            drag = drag_coeff * v ** 2

            new_p = p + v * dt + 0.5 * (a - drag) * dt ** 2
            new_v = v + (a - drag) * dt
            new_a = a

            new_x[i:i + 3] = [new_p, new_v, new_a]

        new_x[12:] = x[12:]
        return new_x

    @staticmethod
    def measurement_function(x):
        return np.array([
            x[0], x[3], x[6], x[9]
        ])

    def fit(self, init_covariance=1.0, meas_noise=0.0005, process_noise=0.001, data_frame=None):
        if data_frame is not None and len(data_frame) > 0:
            first_row = data_frame.iloc[0]
            self.ukf.x = self._create_initial_state(first_row)
        else:
            self.ukf.x = np.zeros(15)

        self.ukf.P = np.eye(15) * init_covariance
        self.ukf.P[1:12:3] *= 100
        self.ukf.P[2:12:3] *= 1000

        self.ukf.R = np.diag(np.full(4, meas_noise))

        q_base = np.full(15, process_noise)
        q_base[[1, 4, 7, 10]] *= 50
        q_base[[2, 5, 8, 11]] *= 200
        self.ukf.Q = np.diag(q_base) * self.dt

    def parse_state_to_dict(self, x):
        """
        Универсальный метод преобразования вектора состояния в словарь {название_колонки: значение}.
        Защищен от изменения порядка или размера вектора.
        """
        output = {}

        # Обрабатываем основные блоки цен
        for name, start_idx in self._state_schema:
            output[f"{name}_ukf"] = x[start_idx]
            output[f"{name}_speed_ukf"] = x[start_idx + 1]
            output[f"{name}_accel_ukf"] = x[start_idx + 2]

        # Если в будущем вы захотите использовать паддинги как признаки:
        # output["pad_0"] = x[12]
        # output["pad_1"] = x[13]
        # output["pad_2"] = x[14]

        return output

    def apply_to_dataframe(self, df):
        filtered_rows = []

        for _, row in df.iterrows():
            z = np.array([row['open'], row['high'], row['low'], row['close']], dtype=np.float64)

            self.ukf.predict()
            self.ukf.update(z)

            # Вместо копирования массива целиком, сразу превращаем его в готовый словарь-строку
            parsed_state = self.parse_state_to_dict(self.ukf.x)
            filtered_rows.append(parsed_state)

        result_df = pd.DataFrame(filtered_rows, index=df.index)
        return result_df


# --- Пример использования (остается прежним) ---
# if __name__ == "__main__":
#     try:
#         import matplotlib.pyplot as plt
#     except ImportError:
#         plt = None
#
#     df = pd.read_csv(r'Input/Stage_2/eurusd_m15_dataset.csv')
#     print(len(df))
#     data = df[['open', 'high', 'low', 'close']].copy()
#
#
    # data = {
    #     'open': measured_price[:-1],
    #     'high': measured_price[:-1] + np.abs(np.random.normal(0, 0.4, time_stamps - 1)),
    #     'low': measured_price[:-1] - np.abs(np.random.normal(0, 0.4, time_stamps - 1)),
    #     'close': measured_price[1:]
    # }
    # df_raw = pd.DataFrame(data).dropna().head(1500)
    #
    # ukf_filter = FinancialUKF(dt_seconds=40)
    #
    # ukf_filter.fit(init_covariance=5.0, meas_noise=2, process_noise=0.2)
    #
    # df_filtered = ukf_filter.apply_to_dataframe(df_raw)
    #
    # print("Сырые данные Close:")
    # print(df_raw['close'].head())
    # print("\nОтфильтрованные данные (первые 5 строк):")
    # print(df_filtered.head())

    # Проверка типов данных после исправления
    # print(f"\nРазмерность выходного DataFrame: {df_filtered.shape}")
    # print(f"Колонки: {list(df_filtered.columns)}")

    # if plt:
    #     plt.figure(figsize=(14, 7))
    #     plt.plot(df_raw['close'].values[1:], label='Raw Price', color='darkred', linewidth=1)
    #     plt.plot(df_filtered['close_ukf'].values, label='Filtered Price (UKF)', color='darkgreen', linewidth=1)
        # plt.plot(df_filtered['close_ukf'].values, label='Filtered Price (UKF)', color='darkblue', linewidth=1)
        # plt.title('Корректная работа фильтра')
        # plt.legend()
        # plt.grid(True)
        # plt.ylim(1.0, 1.045)
        # plt.show()