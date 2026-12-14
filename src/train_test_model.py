import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR

def get_poly_scheduler(model_params, optimizer_params, scheduler_params):
    optimizer = SGD(model_params, **optimizer_params)

    max_epochs = scheduler_params["max_epochs"]
    power = scheduler_params.get("power", 0.9)

    lr_lambda = lambda epoch: max(0.0, 1.0 - epoch / max_epochs) ** power
    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    return optimizer, scheduler


def train_cascade_mvp(
    unet_1: nn.Module,
    unet_2: nn.Module,
    criterion_1: nn.Module,
    criterion_2: nn.Module,
    grid_patcher,       
    train_loader,        
    val_loader,
    max_epochs: int = 50,
    warmup_epochs: int = 5,
    patch_batch_size: int = 2,
    lr: float = 1e-2,
    weight_decay: float = 3e-5,
):
    
    dev_1 = torch.device("cuda:0")
    dev_2 = torch.device("cuda:1")
    unet_1.to(dev_1)
    unet_2.to(dev_2)

    opt_1, sched_1 = get_poly_scheduler(unet_1.parameters(), optimizer_params, scheduler_params)
    opt_2, sched_2 = get_poly_scheduler(unet_2.parameters(), optimizer_params, scheduler_params)

    for epoch in range(max_epochs):
        unet_1.train()
        unet_2.train()

        train_loss_1, train_loss_2 = 0.0, 0.0
        use_stage_2 = epoch >= warmup_epochs

        for x_full, y_full in train_loader:
            # 2. Даунсемплим изначальные данные с помощью интерполяций и загоняем в cuda:0
            x_full_1 = x_full.to(dev_1, non_blocking=True)
            y_full_1 = y_full.to(dev_1, non_blocking=True)

            x_low = F.interpolate(x_full_1, scale_factor=0.5, mode="trilinear", align_corners=False)
            y_low = F.interpolate(y_full_1.float(), scale_factor=0.5, mode="nearest").long()

            # 3. Прогоняем через UNet 1
            opt_1.zero_grad(set_to_none=True)
            preds_1 = unet_1(x_low)
            loss_1 = criterion_1(preds_1, y_low)
            loss_1.backward()
            opt_1.step()
            train_loss_1 += loss_1.detach().cpu().item()

            if use_stage_2:
                # 4. Полученный результат интерполируем до исходного разрешения
                with torch.no_grad():
                    prob_1 = torch.sigmoid(preds_1[0].detach())
                    prob_1_up = F.interpolate(
                        prob_1, size=x_full.shape[2:], mode="trilinear", align_corners=False
                    )

                # 5. Делаем стак каналов (исходный снимок + маски вероятностей от UNet 1)
                # 6. Отправляем полученный тензор в cuda:1
                x_full_2 = x_full.to(dev_2, non_blocking=True)
                y_full_2 = y_full.to(dev_2, non_blocking=True)
                x_cascade = torch.cat([x_full_2, prob_1_up.to(dev_2, non_blocking=True)], dim=1)

                # 7. GridPatcher: режем x_cascade и y_full_2 на патчи для UNet 2
                # (подставь сюда вызов метода твоего GridPatcher, например extract_patches)
                x_patches, y_patches = grid_patcher.extract_patches(x_cascade, y_full_2)

                # 8. Прогоняем мини-батчами через UNet 2 на cuda:1
                stage2_vol_loss = 0.0
                num_steps = 0
                for i in range(0, len(x_patches), patch_batch_size):
                    xb = x_patches[i : i + patch_batch_size]
                    yb = y_patches[i : i + patch_batch_size]




                    opt_2.zero_grad(set_to_none=True)
                    preds_2 = unet_2(xb)
                    loss_2 = criterion_2(preds_2, yb)
                    loss_2.backward()
                    opt_2.step()

                    stage2_vol_loss += loss_2.detach().cpu().item()
                    num_steps += 1

                train_loss_2 += stage2_vol_loss / max(1, num_steps)

        sched_1.step()
        if use_stage_2:
            sched_2.step()

        # --- Валидация и вывод метрик на CPU ---
        unet_1.eval()
        unet_2.eval()
        val_dice_1, val_dice_2 = 0.0, 0.0

        with torch.no_grad():
            for x_full, y_full in val_loader:
                x_full_1 = x_full.to(dev_1, non_blocking=True)
                x_low = F.interpolate(x_full_1, scale_factor=0.5, mode="trilinear", align_corners=False)

                preds_1 = unet_1(x_low)
                prob_1 = torch.sigmoid(preds_1[0])
                prob_1_up = F.interpolate(
                    prob_1, size=x_full.shape[2:], mode="trilinear", align_corners=False
                )

                val_dice_1 += compute_dice_cpu(
                    torch.logit(prob_1_up.clamp(1e-6, 1 - 1e-6)), y_full
                )

                if use_stage_2:
                    x_full_2 = x_full.to(dev_2, non_blocking=True)
                    x_cascade = torch.cat([x_full_2, prob_1_up.to(dev_2, non_blocking=True)], dim=1)

                    # На валидации GridPatcher режет объём, прогоняет через unet_2 и склеивает обратно
                    full_logits_2 = grid_patcher.predict_volume(unet_2, x_cascade, patch_batch_size)
                    val_dice_2 += compute_dice_cpu(full_logits_2, y_full)

        n_train = max(1, len(train_loader))
        n_val = max(1, len(val_loader))
        msg = (
            f"Epoch [{epoch + 1}/{max_epochs}] | "
            f"Stage1 Loss: {train_loss_1 / n_train:.4f} | Stage1 Val Dice: {val_dice_1 / n_val:.4f}"
        )
        if use_stage_2:
            msg += (
                f" || Stage2 Loss: {train_loss_2 / n_train:.4f} | "
                f"Stage2 Val Dice: {val_dice_2 / n_val:.4f}"
            )
        print(msg)
