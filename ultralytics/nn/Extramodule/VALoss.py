import torch
import torch.nn as nn
import torch.nn.functional as F

class VarifocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super(VarifocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        # pred: 预测的置信度，shape [N, C]
        # target: 目标置信度，shape [N, C]
        pred_sigmoid = torch.sigmoid(pred)
        target = target.type_as(pred)
        
        # Varifocal Loss 计算
        weight = self.alpha * pred_sigmoid.pow(self.gamma) * (1 - target) + target
        loss = F.binary_cross_entropy_with_logits(pred, target, weight=weight, reduction='none')
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss