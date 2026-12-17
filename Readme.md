# Trading Tools

Набор утилит для алготрейдинга на MetaTrader 5: торговые советники на MQL5,
детектор пробоев и эксперименты с ML-моделью (TCN) для прогнозирования доходности.

## Структура проекта

| Папка | Содержимое |
|---|---|
| `Breakout/` | Детектор пробоев (`Breakout_detector.py`) |
| `Fit/ver_30_shadow/` | Эксперименты с ML-моделью TCN: подготовка данных из MT5 (M15/H4), фильтр Калмана (UKF), обучение, расчёт фитнес-функций по PnL |
| `News-trader/` | Советник `news-trader.mq5` — торговля на новостях |
| `Trading_emulator/` | Эмулятор торговли — тестирование стратегий на исторических данных |
| `Trailing-SAR/` | Советник `TrailingSAR.mq5` — трейлинг-стоп по Parabolic SAR |

## Требования

- Python 3.10+
- MetaTrader 5 (для экспорта котировок и запуска советников)
- PyTorch (для модели TCN)

## Установка

```bash
git clone https://github.com/ВАШ_ЛОГИН/имя-репозитория.git
cd имя-репозитория
pip install -r requirements.txt
Использование

    Экспортируйте котировки из MT5: python Fit/ver_30_shadow/1_mt5_to_dataset_csv_m15_h4.py
    Примените фильтр Калмана: python Fit/ver_30_shadow/2_ukf_data_to_filter_m15_h4_csv.py
    Обучите модель и оцените стратегию на истории через Trading_emulator.py

Советники .mq5 скопируйте в папку MQL5/Experts/ терминала MetaTrader 5 и скомпилируйте в MetaEditor.
Лицензия

MIT