import torch
import torch.nn as nn


class PoseLoss(nn.Module):
    """
    Custom Loss Function for 6-DOF Pose Regression.

    It implements the 'Learnable Weighting' strategy based on homoscedastic uncertainty,
    as proposed by Kendall et al. in CVPR 2018.

    Loss = Loss_pos * exp(-sx) + sx + Loss_ori * exp(-sq) + sq
    where sx and sq are learnable parameters representing the log variance.
    """

    def __init__(self, learnable=True, init_sx=0.0, init_sq=-4.6):
        """
        Args:
            learnable (bool): If True, learns the weights automatically.
                              If False, uses fixed weights.
            init_sx (float): Initial value for translation log variance.
            init_sq (float): Initial value for rotation log variance.
        """
        super(PoseLoss, self).__init__()
        self.learnable = learnable

        # Define sx and sq as learnable parameters using nn.Parameter
        # sx corresponds to translation uncertainty
        # sq corresponds to rotation uncertainty
        self.sx = nn.Parameter(torch.tensor(init_sx))
        self.sq = nn.Parameter(torch.tensor(init_sq))

        # Basic MSE Loss
        self.loss_fn = nn.MSELoss(reduction='sum')

    def forward(self, pred_pos, pred_ori, gt_pos, gt_ori):
        """
        Args:
            pred_pos, pred_ori: Predictions from the model.
            gt_pos, gt_ori: Ground Truth from the dataset.
        """
        # 1. Compute basic MSE loss for translation and rotation
        loss_pos = self.loss_fn(pred_pos, gt_pos)
        loss_ori = self.loss_fn(pred_ori, gt_ori)

        # 2. Compute weighted loss
        if self.learnable:
            # Automatic weighting based on uncertainty
            # The term 'exp(-s)' acts as a precision weight (1/variance)
            # The term '+ s' acts as a regularizer to prevent s from going to infinity
            loss = loss_pos * torch.exp(-self.sx) + self.sx + \
                   loss_ori * torch.exp(-self.sq) + self.sq
        else:
            # Fallback to fixed weighting (hyperparameter tuning required)
            # Beta is typically set between 100 and 1000 for indoor scenes
            beta = 100.0
            loss = loss_pos + beta * loss_ori

        return loss