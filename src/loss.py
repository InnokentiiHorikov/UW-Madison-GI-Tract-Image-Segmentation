import torch
from torch import nn 


class TverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.8, 
                 beta: float = 0.2, eps: float = 1e-6):

        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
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
            true_pos + self.alpha * false_neg + self.beta * false_pos + self.eps
        )
        
        return (1.0 - tversky_index).mean().to(torch.float32)

