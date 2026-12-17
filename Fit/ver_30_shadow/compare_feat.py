import numpy as np

if __name__ == '__main__':
    dataset = np.load('Input/x_pnl_t.npy')
    live = np.load('live_ukf_6.npy')
    n = dataset[-1, :, :]
    print(n)
    # for sh_0 in range (19600):
    print(dataset.shape)
    print(live.shape)