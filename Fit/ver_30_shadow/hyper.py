symbol = "EURUSDrfd"
num_candells = 196
stoch_k = 7
stoch_d = 3
rsi = 14

threshold = 0.5

# FocalLoss
alpha=0.71
gamma=2

# ReduceLROnPlateau
patience = 360
factor=0.7
mode='max'

max_norm = 5.0
weight_decay = 1e-4

cnn_learning_rate = 5e-5 #основное обучение 5e-5
transformer_learning_rate = 1e-5 #основное обучение 1e-5
head_learning_rate = 5e-5 #основное обучение 5e-5
proj_learning_rate = 1e-5#основное обучение 1e-5

cnn_weight_decay = 1e-8
transformer_weight_decay = 1e-8
head_weight_decay = 1e-8
proj_weight_decay = 1e-8

dropout = 0.1
batch = 256
lost_weight = 34 # коррекция весов для данных с перекосом меток
learning_rate = 0.001 #0.0001
start_of_writing = 0.01 #величина f1_val с которого начнется запись весов на диск
epoch = 10000

# Параметры нейросетей для каждого таймфрейма input_size, hidden_size, num_layers, output_size
input_size_spec= 10
hidden_size_spec = 64      # 64
num_layers = 2             # 2
output_size_spec = 3

time_of_work_min = 3
time_of_work_max = 23

login = 2000093021
server = "AlfaForexRU-Real"
password = "a%66G78MMC"
# То что относится к торговле. Количество сделок, максимальный минус и спред

stop_out_buy = 500
stop_out_sell = 500

num_of_deal = 10000
spread = 0.00026
lot = 0.0002

# Genetic algorithm parameters
num_gen = 2000
population_size = 300
num_parents_mating = 100
ratio = 0.00150

time_arg = ['m15', 'h1', 'h4']
ema_period = 52
cci_period = 12
tenkan_periods = 9       # Периоды для Tenkan-sen
kijun_period = 14      # Периоды для Kijun-sen
macd_fast = 12
macd_slow = 26
macd_sign = 9