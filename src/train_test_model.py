import tqdm
import torch
import torchmetrics
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from pathlib import Path
from torch.optim.lr_scheduler import LambdaLR
import torchio as tio
from torch.utils.data import DataLoader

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
    metrics: torchmetrics.Metric,
    dev: torch.device | str = 'cpu',
    max_epochs: int = 50,
    patch_size: list[int] = (96, 96, 96), 
    patch_overlap: list[int] = (48, 48, 48),
    patch_batch_size: int = 2,
    path_to_save: Path | str = 'best_unet.pt'
):
    
    unet.to(dev)
    metrics.to(dev)
    
    opt, sched = get_poly_scheduler(unet.parameters(), optimizer_params, scheduler_params)
    scaler = torch.amp.GradScaler('cuda')
    
    n_train = max(1, len(train_loader))
    n_val = max(1, len(val_loader))
    best_val_dice = 0.0  
    
    for epoch in range(max_epochs):
        unet.train()
        
        train_loss = 0.0
        
        train_tqdm = tqdm.tqdm(train_loader)
        for batch in train_tqdm:

            image = batch['image'][tio.DATA]
            #[:, 1:] = [Batch, BG + 3 Classes, ...] -> [Batch, 3 Classes, ...]
            mask =   batch['mask'][tio.DATA][:, 1:]

            
            image = image.to(dev, non_blocking=True)
            mask   = mask.to(dev, non_blocking=True)
            #N, C, H, W, D -> N, C, D, H, W
            image, mask = image.permute(0, 1, 4, 2, 3), mask.permute(0, 1, 4, 2, 3)
            
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                preds = unet(image)
                loss = loss_fn(preds, mask)
            loss.backward()
            
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            train_loss += loss.detach().cpu().item()
            
            with torch.no_grad():
                preds_bin = (torch.sigmoid(preds[0]) > 0.5).to(torch.int64)
                metrics.update(preds_bin, mask.to(torch.int64))
            
            train_tqdm.set_description(f"Train loss: {train_loss} ") 
            train_tqdm.refresh() 
        
        sched.step()

        train_metric = metrics.compute().detach().cpu()
        
        msg = (
            f"Epoch [{epoch + 1}/{max_epochs}] | "
            f"Train Loss: {train_loss / n_train} | Train Dice: {train_metric}"
        )
        print(msg)
        
        metrics.reset()
        if (epoch % 4 != 0) and (epoch != max_epochs - 1):
            continue 
        unet.eval()
        
        with torch.no_grad():
            valid_tqdm = tqdm.tqdm(val_loader)
            for subject in valid_tqdm:  # если val_loader отдает tio.Subject
                # 1. Инициализируем сэмплер по сетке и агрегатор для одного 3D-снимка
                grid_sampler = tio.GridSampler(
                    subject, patch_size=patch_size, patch_overlap=patch_overlap
                )
                patch_loader = DataLoader(grid_sampler, batch_size=patch_batch_size)
                aggregator = tio.GridAggregator(grid_sampler, overlap_mode='hann')
            
                for patches_batch in patch_loader:
                    inputs = patches_batch['image'][tio.DATA].to(dev)
                    locations = patches_batch[tio.LOCATION]
                
                    inputs = inputs.permute(0, 1, 4, 2, 3)
                    with torch.amp.autocast(device_type, enabled=use_amp):
                        preds = torch.sigmoid(unet(inputs))
        
                    preds = preds.float().permute(0, 1, 3, 4, 2)
                
                    aggregator.add_batch(preds.cpu(), locations)
                
      
                full_pred = aggregator.get_output_tensor().unsqueeze(0)
                full_mask = subject['mask'][tio.DATA][1:].unsqueeze(0)
                
                with torch.no_grad():
                    preds_bin = (full_pred > 0.5).to(dev, torch.int64)
                    metrics.update(preds_bin, full_mask.to(dev, torch.int64))
        
            
            val_metric = metrics.compute().detach().cpu()
            msg = (
                f"Epoch [{epoch + 1}/{max_epochs}] | "
                f"Validation Dice: {val_metric}"
            )
            print(msg)
            
            mean_val_dice = val_metric.mean().item()
            metrics.reset()
            if mean_val_dice > best_val_dice:
                best_val_dice = mean_val_dice
                torch.save(unet.state_dict(), path_to_save)
                print('New best model saved!')

