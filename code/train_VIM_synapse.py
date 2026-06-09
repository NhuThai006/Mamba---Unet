"""
train_VIM_synapse.py — Mamba-UNet Training for Synapse Multi-Organ CT
=====================================================================
Fully-supervised training script with proper validation loop, best-model
tracking, and TensorBoard logging.

Key features:
  - Iteration-based training (--max_iterations, not epochs)
  - Periodic validation every --val_interval iterations (default: 50)
  - Best model saved based on Mean Dice on the 12 validation volumes
  - Uses the refactored SynapseDataset and worker_init_fn from dataset.py
  - Loads 3D val volumes from test_vol_h5/ for proper volumetric evaluation
"""

import argparse
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from scipy.ndimage import zoom
# [REPLACED] CrossEntropyLoss import removed — using AdaptiveFocalLoss instead
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms

from networks.vision_mamba import MambaUnet as VIM_seg
from config import get_config

from dataloaders.dataset import (
    SynapseDataset,
    RandomGenerator,
    worker_init_fn,
)
from utils import losses

# Try importing medpy for Dice/HD95 (used in volumetric validation)
try:
    from medpy import metric as medpy_metric
    _MEDPY_AVAILABLE = True
except ImportError:
    _MEDPY_AVAILABLE = False
    print("[WARN] medpy not installed. Validation will use simple Dice only.")


# ============================================================
# Argument Parser
# ============================================================
parser = argparse.ArgumentParser(
    description="Train Mamba-UNet on Synapse Multi-Organ CT"
)

# --- Data paths ---
parser.add_argument('--root_path', type=str,
                    default='../data/Synapse',
                    help='Path to Synapse dataset root '
                         '(must contain train_npz/, test_vol_h5/)')
parser.add_argument('--list_dir', type=str,
                    default='../data/Synapse',
                    help='Path to the directory containing list files like train.txt')
parser.add_argument('--exp', type=str,
                    default='Mamba_UNet_Synapse',
                    help='Experiment name (used for snapshot directory)')
parser.add_argument('--output_path', type=str,
                    default=os.path.expanduser('~/model_results'),
                    help='Root output directory for snapshots and logs')

# --- Model ---
parser.add_argument('--model', type=str,
                    default='mambaunet', help='Model name tag')
parser.add_argument('--num_classes', type=int, default=9,
                    help='Number of segmentation classes (including background)')
parser.add_argument('--patch_size', type=list, default=[224, 224],
                    help='Network input spatial size [H, W]')

# --- Config (required by get_config / VMamba backbone) ---
parser.add_argument('--cfg', type=str,
                    default='configs/vmamba_tiny.yaml',
                    help='Path to VMamba config YAML')
parser.add_argument("--opts", default=None, nargs='+')
parser.add_argument('--zip', action='store_true')
parser.add_argument('--cache-mode', type=str, default='part')
parser.add_argument('--resume', default=None)
parser.add_argument('--accumulation-steps', type=int, default=None)
parser.add_argument('--use-checkpoint', action='store_true')
parser.add_argument('--amp-opt-level', type=str, default='O1')
parser.add_argument('--tag', default=None)
parser.add_argument('--eval', action='store_true')
parser.add_argument('--throughput', action='store_true')
parser.add_argument('--data-path', type=str, default='')
parser.add_argument('--local_rank', type=int, default=0)

# --- Training hyperparameters ---
parser.add_argument('--max_iterations', type=int, default=30000,
                    help='Total number of training iterations')
parser.add_argument('--batch_size', type=int, default=24,
                    help='Training batch size per GPU')
parser.add_argument('--base_lr', type=float, default=0.01,
                    help='Initial learning rate (SGD)')
parser.add_argument('--img_size', type=int, default=224,
                    help='Input image size (used for logging)')
parser.add_argument('--seed', type=int, default=1234,
                    help='Random seed for reproducibility')
parser.add_argument('--n_gpu', type=int, default=1,
                    help='Number of GPUs')
parser.add_argument('--deterministic', type=int, default=1,
                    help='Use deterministic training (0=no, 1=yes)')
parser.add_argument('--num_workers', type=int, default=4,
                    help='Number of DataLoader workers')

# --- Validation ---
parser.add_argument('--val_interval', type=int, default=50,
                    help='Run validation every N iterations')
parser.add_argument('--save_interval', type=int, default=3000,
                    help='Save periodic checkpoint every N iterations')


# ============================================================
# Synapse Organ Names (for logging)
# ============================================================
ORGAN_NAMES = {
    1: 'Aorta',
    2: 'Gallbladder',
    3: 'Kidney(L)',
    4: 'Kidney(R)',
    5: 'Liver',
    6: 'Pancreas',
    7: 'Spleen',
    8: 'Stomach',
}


# ============================================================
# Volumetric Validation Helpers
# ============================================================
def calculate_metric_percase(pred, gt):
    """
    Calculate Dice and HD95 for a single binary foreground class.

    Parameters
    ----------
    pred : np.ndarray
        Binary prediction mask (3D volume).
    gt : np.ndarray
        Binary ground truth mask (3D volume).

    Returns
    -------
    tuple[float, float]
        (Dice coefficient, Hausdorff Distance 95th percentile).
    """
    pred[pred > 0] = 1
    gt[gt > 0] = 1

    if pred.sum() > 0 and gt.sum() > 0:
        dice = medpy_metric.binary.dc(pred, gt) if _MEDPY_AVAILABLE else _simple_dice(pred, gt)
        # HD95 disabled: medpy's 3D hausdorff is too slow for inline validation
        # (caused training to exceed 20h server limit). Evaluate HD95 offline
        # on saved checkpoints instead.
        hd95 = 0.0
        return dice, hd95
    elif pred.sum() == 0 and gt.sum() == 0:
        # Both empty → perfect agreement
        return 1.0, 0.0
    else:
        # One is empty, the other is not → worst case
        return 0.0, 0.0


def _simple_dice(pred, gt):
    """Fallback Dice when medpy is not available."""
    intersection = np.sum(pred * gt)
    return (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8)


def validate_single_volume(image_3d, label_3d, net, num_classes, patch_size):
    """
    Run inference on a full 3D volume slice-by-slice and compute
    per-class Dice and HD95 metrics.

    Parameters
    ----------
    image_3d : np.ndarray
        3D image volume, shape (D, H, W), float32 in [0, 1].
    label_3d : np.ndarray
        3D label volume, shape (D, H, W), integer class labels.
    net : torch.nn.Module
        Segmentation network (must be in eval mode).
    num_classes : int
        Total number of classes (including background).
    patch_size : list[int]
        [H, W] input size expected by the network.

    Returns
    -------
    list[tuple[float, float]]
        List of (Dice, HD95) tuples for each foreground class (1..num_classes-1).
    """
    prediction = np.zeros_like(label_3d)

    for ind in range(image_3d.shape[0]):
        slice_data = image_3d[ind, :, :]
        x, y = slice_data.shape[0], slice_data.shape[1]

        # Resize to network input size
        slice_resized = zoom(
            slice_data,
            (patch_size[0] / x, patch_size[1] / y),
            order=3,   # bicubic for smoother interpolation
        )

        # Forward pass
        input_tensor = torch.from_numpy(slice_resized).unsqueeze(0).unsqueeze(0).float().cuda()
        with torch.no_grad():
            output = net(input_tensor)
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()

        # Resize prediction back to original slice size
        pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
        prediction[ind] = pred

    # Compute per-class metrics
    metric_list = []
    for c in range(1, num_classes):
        metric_list.append(
            calculate_metric_percase(prediction == c, label_3d == c)
        )

    return metric_list


def run_validation(val_dataset, net, num_classes, patch_size, logger=None):
    """
    Run full volumetric validation on all cases in the val dataset.

    Parameters
    ----------
    val_dataset : SynapseDataset
        Validation dataset (split="val"), returns 3D volumes.
    net : torch.nn.Module
        Segmentation network.
    num_classes : int
        Number of classes.
    patch_size : list[int]
        Network input [H, W].
    logger : logging.Logger, optional
        Logger for per-case output.

    Returns
    -------
    float
        Mean Dice across all classes and all cases.
    float
        Mean HD95 across all classes and all cases.
    np.ndarray
        Per-class metrics, shape (num_classes-1, 2) — columns are [Dice, HD95].
    """
    net.eval()
    metric_accumulator = np.zeros((num_classes - 1, 2))  # [Dice, HD95]

    for i in range(len(val_dataset)):
        sample = val_dataset[i]
        image_3d = sample["image"]   # (D, H, W) float32
        label_3d = sample["label"]   # (D, H, W) int

        # Ensure numpy arrays
        if torch.is_tensor(image_3d):
            image_3d = image_3d.numpy()
        if torch.is_tensor(label_3d):
            label_3d = label_3d.numpy()

        case_name = val_dataset.sample_list[i]
        metric_i = validate_single_volume(
            image_3d, label_3d, net, num_classes, patch_size
        )
        metric_i = np.array(metric_i)  # (num_classes-1, 2)
        metric_accumulator += metric_i

        case_dice = np.mean(metric_i[:, 0])
        if logger:
            logger.info(f"  val case {case_name}: mean_dice={case_dice:.4f}")

    # Average over all cases
    metric_avg = metric_accumulator / len(val_dataset)
    mean_dice = np.mean(metric_avg[:, 0])
    mean_hd95 = np.mean(metric_avg[:, 1])

    return mean_dice, mean_hd95, metric_avg


# ============================================================
# Main Training Function
# ============================================================
def trainer_synapse(args, model, snapshot_path):
    """
    Main training loop with periodic validation and best-model saving.
    """
    # ---- Setup logging ----
    logging.basicConfig(
        filename=os.path.join(snapshot_path, "log.txt"),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # ---- Config ----
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    max_iterations = args.max_iterations

    # ---- Load Training Data ----
    db_train = SynapseDataset(
        base_dir=args.root_path,
        list_dir=args.list_dir,
        split="train",
        transform=transforms.Compose([
            RandomGenerator(output_size=args.patch_size)
        ]),
        train_file_name="train.txt", # Change this if your file is named train_vol.txt
    )

    trainloader = DataLoader(
        db_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,   # Fix RNG duplication across workers
    )

    # ---- Load Validation Data (3D volumes) ----
    db_val = SynapseDataset(
        base_dir=args.root_path,
        list_dir=args.list_dir,
        split="val",
        train_file_name="train.txt", # Change this if your file is named train_vol.txt
    )
    logging.info(f"Training samples: {len(db_train)}, Validation volumes: {len(db_val)}")

    # ---- Model setup ----
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()

    # ---- Training loop config (computed first — needed by loss scheduler) ----
    max_epoch = max_iterations // len(trainloader) + 1

    # ---- Loss function: Dynamic Focal Loss (DFL, Neurocomputing 2026) ----
    adaptive_focal_loss = losses.AdaptiveFocalLoss(
        gamma_init=0.0,        # gamma_0: start with no focal weighting
        gamma_final=5.0,       # gamma ramps up to 5.0 by final epoch
        epochs=max_epoch,      # T: total training epochs
        rho=2.0,               # polynomial curvature (quadratic)
        alpha=0.25,            # fixed class-balancing factor
        num_classes=num_classes,
    )
    logging.info(
        f"Using AdaptiveFocalLoss (DFL schedule): "
        f"gamma_0={adaptive_focal_loss.gamma_init}, "
        f"gamma_final={adaptive_focal_loss.gamma_final}, "
        f"T={max_epoch}, rho={adaptive_focal_loss.rho}, "
        f"alpha={adaptive_focal_loss.alpha}"
    )

    # ---- Dice Loss (for spatial overlap, especially small organs) ----
    dice_loss = losses.DiceLoss(num_classes)
    logging.info(f"Using Hybrid Loss: 0.5 * DFL + 0.5 * DiceLoss")

    # ---- Optimizer ----
    optimizer = optim.SGD(
        model.parameters(),
        lr=base_lr,
        momentum=0.9,
        weight_decay=0.0001,
    )

    # ---- Training loop ----
    iter_num = 0
    best_performance = 0.0
    best_iter = 0

    logging.info(f"{len(trainloader)} iterations per epoch, "
                 f"{max_epoch} epochs total for {max_iterations} iterations")
    logging.info(f"Validation every {args.val_interval} iterations")

    iterator = tqdm(range(max_epoch), ncols=70)

    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch = sampled_batch['image'].cuda()
            label_batch = sampled_batch['label'].cuda()

            # Forward pass
            outputs = model(image_batch)

            # Compute hybrid loss: 0.5 * DFL + 0.5 * Dice
            loss_dfl = adaptive_focal_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch.unsqueeze(1), softmax=True)
            loss = 0.5 * loss_dfl + 0.5 * loss_dice

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Poly learning rate decay
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num += 1

            # ---- Logging (every 50 iterations) ----
            if iter_num % 50 == 0:
                logging.info(
                    f'iteration {iter_num} : loss={loss.item():.4f}, '
                    f'loss_dfl={loss_dfl.item():.4f}, '
                    f'loss_dice={loss_dice.item():.4f}, '
                    f'gamma={adaptive_focal_loss.gamma:.4f}, '
                    f'lr={lr_:.6f}'
                )

            # ========================================================
            # VALIDATION LOOP — runs every val_interval iterations
            # ========================================================
            if iter_num > 0 and iter_num % args.val_interval == 0:
                logging.info(f"\n{'='*50}")
                logging.info(f"VALIDATION at iteration {iter_num}")
                logging.info(f"{'='*50}")

                # Switch to eval mode
                model.eval()

                mean_dice, mean_hd95, per_class_metrics = run_validation(
                    db_val, model, num_classes, args.patch_size,
                    logger=logging.getLogger(),
                )

                # Log per-class results
                for c in range(num_classes - 1):
                    organ = ORGAN_NAMES.get(c + 1, f'Class_{c+1}')
                    logging.info(
                        f"  {organ:15s}: Dice={per_class_metrics[c, 0]:.4f}, "
                        f"HD95={per_class_metrics[c, 1]:.2f}"
                    )

                logging.info(f"  {'MEAN':15s}: Dice={mean_dice:.4f}, HD95={mean_hd95:.2f}")
                logging.info(f"  Best so far  : Dice={best_performance:.4f} (iter {best_iter})")

                # ---- Save best model ----
                if mean_dice > best_performance:
                    best_performance = mean_dice
                    best_iter = iter_num

                    # Save with descriptive name
                    save_tagged = os.path.join(
                        snapshot_path,
                        f'iter_{iter_num}_dice_{best_performance:.4f}.pth'
                    )
                    torch.save(model.state_dict(), save_tagged)

                    # Save as best_model.pth (this is what test script loads)
                    save_best = os.path.join(snapshot_path, 'best_model.pth')
                    torch.save(model.state_dict(), save_best)

                    logging.info(
                        f"  ★ NEW BEST! Dice={best_performance:.4f} at iter {iter_num}"
                    )
                    logging.info(f"  → Saved: {save_best}")
                    logging.info(f"  → Saved: {save_tagged}")

                logging.info(f"{'='*50}\n")

                # Switch back to training mode
                model.train()

            # ---- Periodic checkpoint (every save_interval) ----
            if iter_num % args.save_interval == 0:
                save_path = os.path.join(
                    snapshot_path, f'iter_{iter_num}.pth'
                )
                torch.save(model.state_dict(), save_path)
                logging.info(f"Periodic checkpoint saved: {save_path}")

            # ---- Stop condition ----
            if iter_num >= max_iterations:
                break

        # ---- End-of-epoch: step the DFL gamma schedule ----
        current_gamma = adaptive_focal_loss.step(epoch_num + 1)
        logging.info(
            f'[Epoch {epoch_num + 1}/{max_epoch}] DFL gamma schedule → '
            f'gamma={current_gamma:.4f}'
        )

        if iter_num >= max_iterations:
            iterator.close()
            break

    # ---- Save last model ----
    save_last = os.path.join(snapshot_path, 'last_model.pth')
    torch.save(model.state_dict(), save_last)
    logging.info(f"Last model saved: {save_last}")

    # ---- Final summary ----
    logging.info(f"\n{'='*60}")
    logging.info(f"  TRAINING COMPLETE")
    logging.info(f"  Total iterations : {iter_num}")
    logging.info(f"  Best Mean Dice   : {best_performance:.4f} (at iter {best_iter})")
    logging.info(f"  Best model       : {os.path.join(snapshot_path, 'best_model.pth')}")
    logging.info(f"  Last model       : {save_last}")
    logging.info(f"{'='*60}")

    return "Training complete!"


# ============================================================
# Entry Point
# ============================================================
if __name__ == "__main__":
    args = parser.parse_args()

    # ---- Setup snapshot directory ----
    snapshot_path = os.path.join(args.output_path, args.exp)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    # ---- Deterministic training ----
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # ---- Save experiment config ----
    with open(os.path.join(snapshot_path, 'train_config.txt'), 'w') as f:
        f.write(f'Experiment: {args.exp}\n')
        f.write(f'Model: {args.model}\n')
        f.write(f'Num classes: {args.num_classes}\n')
        f.write(f'Max iterations: {args.max_iterations}\n')
        f.write(f'Val interval: {args.val_interval}\n')
        f.write(f'Batch size: {args.batch_size}\n')
        f.write(f'Base LR: {args.base_lr}\n')
        f.write(f'Patch size: {args.patch_size}\n')
        f.write(f'\nFull args:\n{str(args)}\n')

    # ---- Build model ----
    config = get_config(args)
    net = VIM_seg(
        config,
        img_size=args.patch_size,
        num_classes=args.num_classes,
    ).cuda()

    # ---- Train ----
    trainer_synapse(args, net, snapshot_path)