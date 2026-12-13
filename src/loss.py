import torch
from torch import nn 
import torch.nn.functional as F

class TverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.5, 
                 class_weights: torch.Tensor | None = None,
                 beta: float = 0.5, eps: float = 1e-6):

        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.to(torch.float32))
        else:
            self.class_weights = None 
            
        self.eps = eps

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        outputs = F.sigmoid(outputs).to(torch.float32)
        

        outputs = outputs.reshape(outputs.shape[0], outputs.shape[1], -1)
        targets = targets.reshape(targets.shape[0],
                                  targets.shape[1], -1).to(torch.float32)

        true_pos = (outputs * targets).sum(dim=(0,2))
        false_pos = ((1 - targets) * outputs).sum(dim=(0, 2))
        false_neg = (targets * (1 - outputs)).sum(dim=(0, 2))
        
        tversky_index = (true_pos + self.eps) / (
           true_pos + self.alpha * false_pos + self.beta * false_neg + self.eps

        )

        loss_per_class = 1.0 - tversky_index
        
        if self.class_weights is not None:
            loss_per_class = loss_per_class * self.class_weights
        
        return loss_per_class.mean()


class CombinedDeepSupervisionLoss(nn.Module):
    def __init__(self,    
                 tversky_weight: float = 1.0,
                 tversky_params: dict | None = None, 
                 class_tversky_weights: torch.Tensor | None = None, 
                
                 bce_weight: float = 1.0,
                 bce_params: dict | None = None,
                 class_bce_weights: torch.Tensor | None = None):
        super(CombinedDeepSupervisionLoss, self).__init__()
                     
        for name, w, shape in [
            ("class_bce_weights", class_bce_weights, (1, -1, 1, 1, 1)),
            ("class_tversky_weights", class_tversky_weights, (-1,)),
        ]:
            tensor = torch.as_tensor(w, dtype=torch.float32).view(shape) if w is not None else None
            self.register_buffer(name, tensor)
    
        self.tversky_weight, self.bce_weight = tversky_weight, bce_weight     

        self.TverskyLoss = TverskyLoss(**(tversky_params or {}), class_weights = self.class_tversky_weights)
        self.BCELoss = nn.BCEWithLogitsLoss(**(bce_params or {}), pos_weight = self.class_bce_weights)
    

    def __compute_signle_layer(self, logits, target):
        tversky_loss = self.TverskyLoss(logits, target)
        bce_loss     = self.BCELoss(logits, target.to(logits.dtype))
        combined_loss = self.tversky_weight * tversky_loss + \
                        self.bce_weight * bce_loss
        return combined_loss
