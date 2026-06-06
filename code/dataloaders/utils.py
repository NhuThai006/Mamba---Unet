"""
utils.py — Medical Segmentation Utilities for Mamba-UNet
========================================================
Contains metrics, loss functions, and post-processing utilities
specific to medical image segmentation (Synapse Multi-Organ CT).

All natural-image functions (Pascal VOC, Cityscapes labels/colormap)
have been removed — they are irrelevant to this project.
"""

import os
import torch
import numpy as np
import torch.nn as nn
from skimage import measure
import scipy.ndimage as nd


def recursive_glob(rootdir='.', suffix=''):
    """
    Recursively find all files with a given suffix under rootdir.

    Parameters
    ----------
    rootdir : str
        Root directory to search.
    suffix : str
        File suffix to match (e.g. '.nii.gz').

    Returns
    -------
    list[str]
        List of absolute file paths matching the suffix.
    """
    return [
        os.path.join(looproot, filename)
        for looproot, _, filenames in os.walk(rootdir)
        for filename in filenames
        if filename.endswith(suffix)
    ]


def generate_param_report(logfile, param):
    """
    Write a parameter report to a log file.

    Parameters
    ----------
    logfile : str
        Path to the output log file.
    param : dict or object
        Parameters to log (will be converted to string).
    """
    with open(logfile, 'w') as log_file:
        log_file.write(str(param))


# ============================================================
# Loss Functions
# ============================================================
def cross_entropy2d(logit, target, ignore_index=255,
                    weight=None, size_average=True, batch_average=True):
    """
    2D cross-entropy loss for dense pixel classification.

    Parameters
    ----------
    logit : torch.Tensor
        Network output of shape (N, C, H, W).
    target : torch.Tensor
        Ground truth labels of shape (N, 1, H, W) or (N, H, W).
    ignore_index : int
        Label value to ignore in loss computation.
    weight : list or None
        Per-class weights for the cross-entropy loss.
    size_average : bool
        If True, divide loss by spatial dimensions (H × W).
    batch_average : bool
        If True, divide loss by batch size.

    Returns
    -------
    torch.Tensor
        Scalar loss value.
    """
    n, c, h, w = logit.size()
    target = target.squeeze(1)

    if weight is None:
        criterion = nn.CrossEntropyLoss(
            weight=weight, ignore_index=ignore_index, reduction='sum'
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=torch.from_numpy(np.array(weight)).float().cuda(),
            ignore_index=ignore_index,
            reduction='sum',
        )

    loss = criterion(logit, target.long())

    if size_average:
        loss /= (h * w)
    if batch_average:
        loss /= n

    return loss


def lr_poly(base_lr, iter_, max_iter=100, power=0.9):
    """
    Polynomial learning rate decay.

    Parameters
    ----------
    base_lr : float
        Initial learning rate.
    iter_ : int
        Current iteration.
    max_iter : int
        Total number of iterations.
    power : float
        Polynomial power (default 0.9).

    Returns
    -------
    float
        Decayed learning rate.
    """
    return base_lr * ((1 - float(iter_) / max_iter) ** power)


# ============================================================
# Medical Segmentation Metrics
# ============================================================
def get_iou(pred, gt, n_classes=9):
    """
    Compute mean Intersection-over-Union (IoU) across all classes.

    Parameters
    ----------
    pred : torch.Tensor
        Predicted segmentation maps, shape (N, H, W).
    gt : torch.Tensor
        Ground truth segmentation maps, shape (N, H, W).
    n_classes : int
        Number of classes (default 9 for Synapse multi-organ).

    Returns
    -------
    float
        Sum of per-image mean IoU (divide by N for the average).
    """
    total_iou = 0.0
    for i in range(len(pred)):
        pred_tmp = pred[i]
        gt_tmp = gt[i]

        intersect = [0] * n_classes
        union = [0] * n_classes
        for j in range(n_classes):
            match = (pred_tmp == j) + (gt_tmp == j)
            it = torch.sum(match == 2).item()
            un = torch.sum(match > 0).item()
            intersect[j] += it
            union[j] += un

        iou = []
        for k in range(n_classes):
            if union[k] == 0:
                continue
            iou.append(intersect[k] / union[k])

        if len(iou) > 0:
            img_iou = sum(iou) / len(iou)
        else:
            img_iou = 0.0
        total_iou += img_iou

    return total_iou


def get_dice(pred, gt):
    """
    Compute binary Dice coefficient (foreground vs background).

    Parameters
    ----------
    pred : torch.Tensor
        Binary predicted masks, shape (N, H, W).
    gt : torch.Tensor
        Binary ground truth masks, shape (N, H, W).

    Returns
    -------
    float
        Sum of per-image Dice scores (divide by N for the average).
    """
    total_dice = 0.0
    pred = pred.long()
    gt = gt.long()
    for i in range(len(pred)):
        pred_tmp = pred[i]
        gt_tmp = gt[i]
        dice = (
            2.0 * torch.sum(pred_tmp * gt_tmp).item()
            / (1.0 + torch.sum(pred_tmp ** 2) + torch.sum(gt_tmp ** 2)).item()
        )
        total_dice += dice

    return total_dice


def get_mc_dice(pred, gt, num=2):
    """
    Compute multi-class Dice coefficient (excluding background class 0).

    Parameters
    ----------
    pred : torch.Tensor
        Predicted class labels, shape (N, H, W).
    gt : torch.Tensor
        Ground truth class labels, shape (N, H, W).
    num : int
        Total number of classes including background (default 2).

    Returns
    -------
    np.ndarray
        Array of shape (num-1,) with summed Dice per foreground class.
        Divide by N for the per-class average.
    """
    total_dice = np.zeros(num - 1)
    pred = pred.long()
    gt = gt.long()
    for i in range(len(pred)):
        for j in range(1, num):
            pred_tmp = (pred[i] == j)
            gt_tmp = (gt[i] == j)
            dice = (
                2.0 * torch.sum(pred_tmp * gt_tmp).item()
                / (1.0 + torch.sum(pred_tmp ** 2) + torch.sum(gt_tmp ** 2)).item()
            )
            total_dice[j - 1] += dice
    return total_dice


def post_processing(prediction):
    """
    Post-process a binary segmentation mask by:
      1. Filling holes in the binary mask.
      2. Removing small connected components (< 20% of total volume).

    Parameters
    ----------
    prediction : np.ndarray
        Binary prediction mask (2D or 3D).

    Returns
    -------
    np.ndarray
        Cleaned binary prediction mask.
    """
    prediction = nd.binary_fill_holes(prediction)
    label_cc, num_cc = measure.label(prediction, return_num=True)
    total_cc = np.sum(prediction)

    if total_cc == 0:
        return prediction

    for cc in range(1, num_cc + 1):
        single_cc = (label_cc == cc)
        single_vol = np.sum(single_cc)
        if single_vol / total_cc < 0.2:
            prediction[single_cc] = 0

    return prediction
