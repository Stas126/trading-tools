import torch
from torch.utils.data import DataLoader
import hyper as hp
from torch.utils.tensorboard import SummaryWriter
import time
import datetime
import numpy as np
from tqdm import tqdm
from custom_loss_TCN import CustomTCNLoss


class FitnessCalculatorOne:
    def __init__(self, model_train, model_test, dataset_train, dataset_tr, dataset_val, at_0, at_1):
        self.model_train = model_train
        self.model_test = model_test
        self.dataset_train = dataset_train
        self.dataset_tr = dataset_tr
        self.dataset_val = dataset_val
        self.at_0 = at_0
        self.at_1 = at_1
        self.max_sum = float('-inf')
        self.tr_loss = float('inf')
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def predict_val(self):
        self.model_train.to(self.device)
        _ = self.predict_fit_val()

    def predict_fit_val(self, spread_frac=0.0001):

        self.model_train.eval()

        all_preds = []
        all_signals = []
        all_r = []
        all_y = []

        with torch.no_grad():
            # Важно: shuffle=False для валидации, чтобы сохранить временной порядок
            val_loader = DataLoader(
                self.dataset_val,
                batch_size=hp.batch,
                shuffle=False,
                num_workers=0,
                pin_memory=False
            )

            for xb, yb, rb in tqdm(val_loader, desc="Валидация"):
                xb = xb.to(self.device)
                yb = yb.squeeze().to(self.device)
                rb = rb.squeeze().cpu().numpy()

                pred = self.model_train(xb).squeeze().detach().cpu().numpy()
                signal = (pred > 0).astype(float) * 2 - 1

                all_preds.append(pred)
                all_signals.append(signal)
                all_r.append(rb)
                all_y.append(yb.cpu().numpy())

        print(type(all_preds[0]), all_preds[0])
        preds = np.concatenate(all_preds)
        abs_preds = np.abs(preds)
        signals = np.concatenate(all_signals)
        r_raw = np.concatenate(all_r)
        y_win = np.concatenate(all_y)
        np.save('val_targets.npy', y_win)
        np.save('val_preds_raw.npy', preds)  # сырые прогнозы со знаком
        np.save('val_preds_abs.npy', np.abs(preds))  # модули — для порогов


        # --- НАЧАЛО ДИАГНОСТИКИ ---
        print("\n" + "=" * 40)
        print("[DIAGNOSTICS] Анализ связи предсказаний и реальности")
        print("=" * 40)

        # 1. Базовая статистика
        print(f"Mean Pred: {preds.mean():.8f}, Std Pred: {preds.std():.8f}")
        print(f"Mean Real Return (r_raw): {r_raw.mean():.8f}, Std Real: {r_raw.std():.8f}")

        # 2. Корреляция между тем, что предсказала модель, и тем, что реально произошло
        corr_check = np.corrcoef(preds, r_raw)[0, 1]
        print(f"Corr(Pred, Real Return): {corr_check:.6f}")
        std_ratio = preds.std() / y_win.std()
        print(f"Std Ratio (Pred/Real): {std_ratio:.2f}")

        # 3. Средняя доходность при сигнале BUY и SELL
        buy_mask = signals == 1
        sell_mask = signals == -1

        avg_buy_ret = r_raw[buy_mask].mean() if buy_mask.any() else 0
        avg_sell_ret = r_raw[sell_mask].mean() if sell_mask.any() else 0

        print(f"Avg Return on BUY signals:  {avg_buy_ret:.8f} ({buy_mask.sum()} trades)")
        print(f"Avg Return on SELL signals: {avg_sell_ret:.8f} ({sell_mask.sum()} trades)")

        # 4. Проверка на Look-ahead: совпадает ли метка y с реальной доходностью r_raw?
        print(f"Corr(Label Y, Real Return r_raw): {np.corrcoef(y_win, r_raw)[0, 1]:.6f}")
        print("=" * 40)
        # --- КОНЕЦ ДИАГНОСТИКИ ---

        # ---------- FLAT-бэктест со свипом по квантильному порогу ----------
        strength = np.abs(preds)

        best = None
        for q in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:

            thr = np.quantile(strength, q)  # нижние q% не торгуем
            pos = np.where(strength > thr, signals, 0.0)  # позиция: 0 / +1 / -1

            # издержки: только при изменении позиции (вход, выход, флип)
            prev = np.zeros_like(pos)
            prev[1:] = pos[:-1]
            change = pos != prev
            n_costs = np.where(change, 1.0, 0.0)
            # флип (было -1, стало +1 или наоборот) — это две сделки
            n_costs[change & (prev != 0) & (pos != 0)] = 2.0
            cost = spread_frac * n_costs

            pnl_q = pos * r_raw - cost

            in_market = int((pos != 0).sum())
            n_entries = int(((prev == 0) & (pos != 0)).sum())
            n_flips = int(((prev != 0) & (pos != 0) & (pos != prev)).sum())
            gross = (pos * r_raw).sum()
            sharpe_q = pnl_q.mean() / (pnl_q.std() + 1e-12)

            print(q, np.quantile(abs_preds, 1 - q))
            print(f"[FLAT q={q:.2f}] thr={thr:.3f} in_market={in_market}/{len(pos)} "
                  f"entries={n_entries} flips={n_flips} "
                  f"gross={gross:.2f} cost={cost.sum():.2f} "
                  f"pnl={pnl_q.sum():.4f} sharpe={sharpe_q:.3f}")

            # критерий выбора — чистый pnl; поменяйте на sharpe_q при желании
            if best is None or pnl_q.sum() > best["pnl_sum"]:
                best = {
                    "q": q, "thr": thr, "pos": pos, "pnl": pnl_q,
                    "pnl_sum": pnl_q.sum(), "sharpe": sharpe_q,
                    "entries": n_entries, "flips": n_flips,
                    "cost_sum": cost.sum(), "gross": gross,
                }

        print(f"[FLAT best] q={best['q']:.2f} pnl={best['pnl_sum']:.4f} "
              f"sharpe={best['sharpe']:.3f}")

        # ---------- Метрики стратегии (от FLAT) ----------
        pnl = best["pnl"]
        cum_pnl = np.cumsum(pnl)
        total_pnl = cum_pnl[-1]
        avg_pnl = pnl.mean()
        std_pnl = pnl.std()
        sharpe = pnl.mean() / (pnl.std() + 1e-8)

        peak = np.maximum.accumulate(cum_pnl)
        max_dd = (peak - cum_pnl).max()

        # ---------- Классические метрики модели ----------
        mse = np.mean((preds - y_win) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(preds - y_win))

        if len(np.unique(preds)) > 1:
            corr = np.corrcoef(preds, y_win)[0, 1]
        else:
            corr = 0.0

        acc_dir = np.mean(signals == np.sign(r_raw))

        # R2
        ss_res = np.sum((y_win - preds) ** 2)
        ss_tot = np.sum((y_win - np.mean(y_win)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        print(f'Train Loss: {self.tr_loss:.10f}')
        print(f'Val MSE: {mse:.10f}')
        print(f'R2: {r2:.10f}, RMSE: {rmse:.10f}')
        print(f'Corr: {corr:.10f}, Acc Dir: {acc_dir:.10f}')
        print(f'Sharpe: {sharpe:.4f}, Max DD: {max_dd:.6f}')
        print(f'[FLAT] pnl={total_pnl:.4f}, entries={best["entries"]}, flips={best["flips"]}')
        print("=" * 40)

        return {
            "total_pnl": float(total_pnl),
            "avg_pnl_per_bar": float(avg_pnl),
            "std_pnl_per_bar": float(std_pnl),
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(max_dd),
            "best_q": best["q"],
            "n_entries": best["entries"],
            "n_flips": best["flips"],
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
            "r2": float(r2),
            "corr_pred_y": float(corr),
            "accuracy_direction": float(acc_dir),
            'signals': signals,
            'pnl': cum_pnl,
            'preds': preds,
            'r_raw': r_raw
        }

    def fitness(self):

        device = self.device
        self.model_train.to(device)

        optimizer = self.model_train.configure_optimizers()
        # criterion = nn.MSELoss()
        criterion = CustomTCNLoss(mse_weight=1.0, cos_weight=0.5, bias_weight=5.0)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode=hp.mode,          # 'min' для loss, 'max' для корреляции/Sharpe
            factor=hp.factor,
            patience=hp.patience
        )

        writer = SummaryWriter('runs/e')
        epochs = hp.epoch

        counter = 0
        Acc_Dir_max = -float('inf')  # для early stopping по корреляции
        loss_min = float('inf')  # для early stopping по loss (если нужно)

        dataloader_train = DataLoader(
            self.dataset_train,
            batch_size=hp.batch,
            shuffle=False,       # для временных рядов shuffle на train лучше включать только через индексы
            num_workers=0,
            pin_memory=False
        )

        start_epoch = 1
        for epoch in range(start_epoch, epochs + 1):
            time_epoch_start = time.time()
            self.model_train.train()
            total_loss = 0.0
            total_examples = 0

            for x_batch, labels_batch, _ in dataloader_train:
                x_batch = x_batch.to(device)
                labels_batch = labels_batch.squeeze().to(device)

                optimizer.zero_grad()
                predict = self.model_train(x_batch).squeeze()

                loss = criterion(predict, labels_batch)

                loss.backward()
                optimizer.step()

                batch_size = labels_batch.size(0)
                total_loss += loss.item() * batch_size
                total_examples += batch_size

            self.tr_loss = total_loss / total_examples if total_examples > 0 else 0.0

            # Валидация
            print(f'\nЭпоха: {epoch}')
            val_metrics = self.predict_fit_val(spread_frac=0.0001)
            val_loss = val_metrics['mse']
            r2_val = val_metrics['r2']
            rmse_val = val_metrics['rmse']
            corr_val = val_metrics['corr_pred_y']
            acc_dir_val = val_metrics['accuracy_direction']
            sharpe_val = val_metrics['sharpe_ratio']
            max_dd_val = val_metrics['max_drawdown']

            # Scheduler: передаём ту метрику, по которой хотим оптимизировать
            # Если mode='min' — лучше val_loss. Если mode='max' — можно corr или sharpe.
            scheduler_metric = val_loss if hp.mode == 'min' else corr_val
            scheduler.step(scheduler_metric)

            last_lr = scheduler.get_last_lr()[0]
            lr_prev = getattr(self, 'lr_prev', 0.0)
            if abs(last_lr - lr_prev) > 1e-9:
                for i, param_group in enumerate(optimizer.param_groups):
                    print(f"Epoch {epoch}: Group {i} LR = {param_group['lr']:.8f}")

            time_epoch_end = time.time()
            epoch_duration = int(time_epoch_end - time_epoch_start)
            duration_str = str(datetime.timedelta(seconds=epoch_duration))
            end_time_str = datetime.datetime.fromtimestamp(time_epoch_end).strftime("%H:%M:%S")



            print(f'Прошло времени: {duration_str}, окончание: {end_time_str}')

            # Логирование в TensorBoard
            writer.add_scalar('LR/Train', last_lr, epoch)
            writer.add_scalar('Loss/Train', self.tr_loss, epoch)
            writer.add_scalar('Metrics/Val_MSE', val_loss, epoch)
            writer.add_scalar('Metrics/R2', r2_val, epoch)
            writer.add_scalar('Metrics/RMSE', rmse_val, epoch)
            writer.add_scalar('Metrics/Corr', corr_val, epoch)
            writer.add_scalar('Metrics/Acc_Dir', acc_dir_val, epoch)
            writer.add_scalar('Metrics/Sharpe', sharpe_val, epoch)
            writer.add_scalar('Metrics/Max_DD', max_dd_val, epoch)

            for name, param in self.model_train.named_parameters():
                writer.add_histogram(f"Weights/{name}", param.data, epoch)
                if param.grad is not None:
                    writer.add_histogram(f"Gradients/{name}", param.grad, epoch)

            # Early stopping и сохранение чекпоинта
            # Вариант 1: по корреляции (если mode='max')
            if acc_dir_val > Acc_Dir_max:
                Acc_Dir_max = acc_dir_val
                counter = 0
                save_checkpoint = True
            # Вариант 2: по loss (если mode='min')
            elif val_loss < loss_min:
                loss_min = val_loss
                counter = 0
                save_checkpoint = True
            else:
                counter += 1
                save_checkpoint = False

            if save_checkpoint:
                model_name = (f'{self.at_0}/'
                              f'checkpoint_tcn_'
                              f'accdir_{acc_dir_val * 100_000:.0f}_'
                              f'sharpe_{sharpe_val * 100:.0f}.pth')

                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model_train.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': self.tr_loss,
                    'val_loss': val_loss,
                    'r2': r2_val,
                    'rmse': rmse_val,
                    'corr_coeff': corr_val,
                    'accuracy_direction': acc_dir_val,
                    'sharpe': sharpe_val,
                    'max_dd': max_dd_val
                }
                torch.save(checkpoint, model_name)
                print(f"Checkpoint saved as {model_name}")

            if counter > hp.patience + 50:  # небольшой запас
                print("Early stopping triggered.")
                break

        writer.close()
