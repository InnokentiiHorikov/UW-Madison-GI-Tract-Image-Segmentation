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
    unet: nn.Module,
    loss_fn: nn.Module, 
    optimizer_params, 
    scheduler_params,
    train_loader,        
    val_loader,
    grid_patcher,
    metrics: torchmetrics.Metric,
    dev: torch.device | str = 'cpu',
    max_epochs: int = 50,
    patch_batch_size: int = 2,
):
    
    unet.to(dev)
    metrics.to(dev)
    
    opt, sched = get_poly_scheduler(unet.parameters(), optimizer_params, scheduler_params)
    
    for epoch in range(max_epochs):
        unet.train()
        train_loss = 0.0
        
        train_tqdm = tqdm.tqdm(train_loader)
        for batch in train_tqdm:
            
            image = batch['image'].data
            #[:, 1:] = [Batch, BG + 3 Classes, ...] -> [Batch, 3 Classes, ...]
            mask =   batch['mask'].data[:, 1:]

            
            image = image.to(dev, non_blocking=True)
            mask   = mask.to(dev, non_blocking=True)
            #N, C, H, W, D -> N, C, D, H, W
            image, mask = image.permute(0, 1, 4, 2, 3), mask.permute(0, 1, 4, 2, 3)
            
            opt.zero_grad(set_to_none=True)
            
            preds = unet(images)
            loss = loss_fn(preds, mask)
            loss.backward()
            
            opt.step()
            train_loss += loss.detach().cpu().item()
            
            with torch.no_grad():
                preds_bin = (torch.sigmoid(preds) > 0.5).to(torch.int64)
                M = metrics(preds_bin, mask.to(torch.int64)).detach().cpu().item()
            
            train_tqdm.set_description(f"Train loss: {train_loss}  Metrics loss: {M}") 
            train_tqdm.refresh() 
        
        sched.step()

        unet.eval()
        
        val_loss, val_dice = 0.0, 0.0

        with torch.no_grad():
            valid_tqdm = tqdm.tqdm(valid_loader)
            for batch in valid_tqdm:
                images = batch['image'].data
                mask =   batch['mask'].data[:, 1:]
                
                images = images.to(dev, non_blocking=True)
                mask   = mask.to(dev, non_blocking=True)
    
                preds = unet(images)
                loss = loss_fn(preds, mask)

                val_loss += loss.detach().cpu().item()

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
