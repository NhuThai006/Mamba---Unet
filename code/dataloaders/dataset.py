"""
dataset.py — Synapse Multi-Organ CT DataLoader for Mamba-UNet
=============================================================
Provides the SynapseDataset class for training (2D slices from .npz)
and validation (3D volumes from .npy.h5), with robust spatial
augmentations and proper multi-worker RNG seeding.

Key fixes over the original codebase:
  1. CTAugment import failure is now LOUD (warning), not silent.
  2. RandomGenerator uses independent coin flips — each augmentation
     fires independently so samples are very unlikely to be unaugmented.
  3. worker_init_fn re-seeds BOTH numpy and random per DataLoader worker
     to prevent duplicate batches from iterate_eternally.
  4. window_and_normalize has a defensive guard against pre-normalized
     data (values already in [0, 1]) to prevent collapsing to ~0.3125.
"""

import os
import cv2
import torch
import random
import warnings
import numpy as np
from torch.utils.data import Dataset
import h5py
from torchvision import transforms
import itertools
from torch.utils.data.sampler import Sampler


# ============================================================
# CTAugment — optional dependency with LOUD warning on failure
# ============================================================
_CTAUGMENT_AVAILABLE = False
try:
    import augmentations
    from augmentations.ctaugment import OPS
    _CTAUGMENT_AVAILABLE = True
except ImportError:
    warnings.warn(
        "CTAugment not available. CTATransform will be disabled. "
        "Standard spatial augmentations (RandomGenerator) are unaffected.",
        ImportWarning,
    )


# ============================================================
# CT Normalization
# ============================================================
def window_and_normalize(image, min_hu=-125, max_hu=275):
    """
    Applies standard abdominal CT Hounsfield Unit windowing and
    normalizes pixel intensities to [0, 1].

    If the input data appears to already be in [0, 1] (e.g. from
    pre-processed NPZ files that already had normalization applied),
    the windowing step is skipped to avoid collapsing all values to
    a near-constant (~0.3125).

    Parameters
    ----------
    image : np.ndarray
        2D or 3D array. Raw HU values or pre-normalized [0, 1].
    min_hu : float
        Lower HU bound for clipping (default: -125).
    max_hu : float
        Upper HU bound for clipping (default:  275).

    Returns
    -------
    np.ndarray
        Float32 array with values in [0.0, 1.0].
    """
    # Guard: detect pre-normalized data
    if image.max() <= 1.0 and image.min() >= 0.0:
        if not getattr(window_and_normalize, '_warned', False):
            warnings.warn(
                "Input data appears pre-normalized to [0, 1]. "
                "HU windowing is SKIPPED. If this is incorrect, "
                "regenerate NPZ files from raw NIfTI volumes using "
                "synapse_data_processing.py.",
                UserWarning,
            )
            window_and_normalize._warned = True
        return image.astype(np.float32)

    # Standard HU windowing → [0, 1]
    image = np.clip(image, min_hu, max_hu)
    image = (image - min_hu) / (max_hu - min_hu)
    return image.astype(np.float32)


# ============================================================
# Worker RNG Seeding
# ============================================================
def worker_init_fn(worker_id):
    """
    Re-seed numpy and random for each DataLoader worker.

    Without this, all workers forked from the main process inherit
    the same numpy RNG state. This causes iterate_eternally() to
    produce identical permutations across workers, resulting in
    duplicate batches and reduced effective dataset diversity.

    Usage:
        DataLoader(..., worker_init_fn=worker_init_fn)
    """
    # torch.initial_seed() is unique per worker (set by PyTorch)
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


# ============================================================
# In-memory Split Data
# ============================================================
def load_and_split_data_in_memory(train_txt_path):
    """
    Đọc file train.txt, gom nhóm slice theo case và chia thành tập train/val in-memory.
    Không ghi file ra ổ cứng. Trả về 2 lists chứa text các slices.
    """
    with open(train_txt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    cases = []
    slices_by_case = {}
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        case_id = line[:8]
        if case_id not in slices_by_case:
            cases.append(case_id)
            slices_by_case[case_id] = []
            
        slices_by_case[case_id].append(line)
        
    total_cases = len(cases)
    
    train_cases = cases[:14]
    val_cases = cases[14:]
    
    train_slices = []
    for c in train_cases:
        train_slices.extend(slices_by_case[c])
        
    val_slices = []
    for c in val_cases:
        val_slices.extend(slices_by_case[c])
        
    print(f"[In-memory Split] Total cases: {total_cases}")
    print(f"[In-memory Split] Train: {len(train_cases)} cases -> {len(train_slices)} slices")
    print(f"[In-memory Split] Val: {len(val_cases)} cases -> {len(val_slices)} slices")
    
    return train_slices, val_slices, val_cases, slices_by_case


# ============================================================
# Dataset Class
# ============================================================
class SynapseDataset(Dataset):
    """
    Synapse Multi-Organ CT dataset for 2D training and 3D evaluation.

    Training split:
        Loads individual 2D slices from train_npz/<name>.npz
        Each .npz contains 'image' (H, W) float32 and 'label' (H, W) int.
        Names are read from train_slices.txt.

    Validation split:
        Loads full 3D volumes from test_vol_h5/<name>.npy.h5
        Each .h5 contains 'image' (D, H, W) and 'label' (D, H, W).
        Names are read from val.txt.

    Parameters
    ----------
    base_dir : str
        Root directory of the Synapse dataset (contains train_npz/,
        test_vol_h5/, train_slices.txt, val.txt).
    split : str
        "train" or "val".
    num : int, optional
        If set, truncate training sample list to this many entries.
        Useful for quick debugging runs.
    transform : callable, optional
        Transform to apply to each sample dict.
        For training, typically RandomGenerator(output_size).
    ops_weak, ops_strong : optional
        CTAugment policy ops. Both must be provided or both None.
    """

    def __init__(
        self,
        base_dir=None,
        list_dir=None,
        split="train",
        num=None,
        transform=None,
        ops_weak=None,
        ops_strong=None,
        train_file_name="train.txt",
        test_file_name="test_vol.txt"
    ):
        self._base_dir = base_dir
        self._list_dir = list_dir if list_dir is not None else base_dir
        self.sample_list = []
        self.split = split
        self.transform = transform
        self.ops_weak = ops_weak
        self.ops_strong = ops_strong

        assert bool(ops_weak) == bool(ops_strong), (
            "For CTAugment policies, provide both ops_weak and ops_strong, "
            "or neither."
        )
        if ops_weak is not None and not _CTAUGMENT_AVAILABLE:
            raise RuntimeError(
                "CTAugment ops were provided but the augmentations module "
                "could not be imported. Install it or use transform=RandomGenerator."
            )

        # Load and split data from train.txt (or dynamic file name) directly in RAM
        train_txt_path = os.path.join(self._list_dir, train_file_name)
        
        # Safely handle missing file by giving a clear error message
        if not os.path.exists(train_txt_path):
            raise FileNotFoundError(f"Training list file not found: {train_txt_path}. Please provide correct 'list_dir' and 'train_file_name'.")

        train_slices, val_slices, val_cases, val_slices_by_case = load_and_split_data_in_memory(train_txt_path)

        if self.split == "train":
            self.sample_list = train_slices
        elif self.split == "val":
            # Use volumetric validation by default to avoid crashing train_VIM_synapse.py
            # If 2D slices are needed for validation, change this to: self.sample_list = val_slices
            self.sample_list = val_cases
            self.val_slices_by_case = val_slices_by_case
        elif self.split == "test":
            split_file = os.path.join(self._list_dir, test_file_name)
            if not os.path.exists(split_file):
                raise FileNotFoundError(f"Test list file not found: {split_file}")
            with open(split_file, "r") as f:
                self.sample_list = [line.strip() for line in f if line.strip()]
        else:
            raise ValueError(f"Unknown split: {self.split}. Use 'train', 'val', or 'test'.")

        # Optional truncation for debugging
        if num is not None and self.split == "train":
            self.sample_list = self.sample_list[:num]

        print(f"[SynapseDataset] split={self.split}, total {len(self.sample_list)} samples")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case = self.sample_list[idx]

        if self.split == "train":
            # Load 2D slice from .npz
            path = os.path.join(self._base_dir, "train_npz", f"{case}.npz")
            data = np.load(path)
            image = data["image"]   # (H, W) float32
            label = data["label"]   # (H, W) int
            
        elif self.split == "val":
            # Stack 2D slices dynamically into a 3D volume for validation loop
            slices_for_case = self.val_slices_by_case[case]
            images_3d, labels_3d = [], []
            for slice_name in slices_for_case:
                path = os.path.join(self._base_dir, "train_npz", f"{slice_name}.npz")
                data = np.load(path)
                images_3d.append(data["image"])
                labels_3d.append(data["label"])
            image = np.stack(images_3d, axis=0) # (D, H, W) float32
            label = np.stack(labels_3d, axis=0) # (D, H, W) int
            
        else: # test
            # Load 3D volume from .npy.h5
            path = os.path.join(self._base_dir, "test_vol_h5", f"{case}.npy.h5")
            h5f = h5py.File(path, "r")
            image = np.array(h5f["image"])   # (D, H, W) float32
            label = np.array(h5f["label"])   # (D, H, W) int
            h5f.close()

        # Apply HU windowing (no-op if data is already in [0, 1])
        image = window_and_normalize(image)

        sample = {"image": image, "label": label}

        # Apply transforms (training only)
        if self.split == "train" and self.transform is not None:
            if None not in (self.ops_weak, self.ops_strong):
                sample = self.transform(sample, self.ops_weak, self.ops_strong)
            else:
                sample = self.transform(sample)

        sample["idx"] = idx
        return sample


# Backward-compatible alias for existing training scripts that
# reference the old class name.
BaseDataSets_Synapse = SynapseDataset


# ============================================================
# Augmentation Helpers
# ============================================================
def random_rot_flip(image, label=None):
    """Random 90° rotation + random axis flip."""
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    if label is not None:
        label = np.rot90(label, k)
        label = np.flip(label, axis=axis).copy()
        return image, label
    else:
        return image


def random_rotate(image, label):
    """Random continuous rotation in [-20°, 20°]."""
    angle = np.random.randint(-20, 20)
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    image = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    label = cv2.warpAffine(
        label.astype(np.float32), M, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REFLECT_101,
    ).astype(label.dtype)
    return image, label


def _center_crop_or_pad(image, label, target_h, target_w):
    """
    Center-crop or zero-pad an image/label pair to (target_h, target_w).
    Used after random scaling to restore the original spatial dimensions.
    """
    h, w = image.shape[:2]

    # --- Height ---
    if h > target_h:
        start_h = (h - target_h) // 2
        image = image[start_h : start_h + target_h, :]
        label = label[start_h : start_h + target_h, :]
    elif h < target_h:
        pad_top = (target_h - h) // 2
        pad_bot = target_h - h - pad_top
        image = np.pad(image, ((pad_top, pad_bot), (0, 0)), mode="constant")
        label = np.pad(label, ((pad_top, pad_bot), (0, 0)), mode="constant")

    # --- Width ---
    h, w = image.shape[:2]  # refresh after height crop/pad
    if w > target_w:
        start_w = (w - target_w) // 2
        image = image[:, start_w : start_w + target_w]
        label = label[:, start_w : start_w + target_w]
    elif w < target_w:
        pad_left = (target_w - w) // 2
        pad_right = target_w - w - pad_left
        image = np.pad(image, ((0, 0), (pad_left, pad_right)), mode="constant")
        label = np.pad(label, ((0, 0), (pad_left, pad_right)), mode="constant")

    return image, label


def random_scale(image, label, scale_range=(0.8, 1.2)):
    """
    Randomly scale the image and label, then center-crop/pad
    back to the original spatial dimensions.
    """
    scale = np.random.uniform(*scale_range)
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)

    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    label = cv2.resize(
        label.astype(np.float32), (new_w, new_h),
        interpolation=cv2.INTER_NEAREST,
    ).astype(label.dtype)

    # Restore to original size
    image, label = _center_crop_or_pad(image, label, h, w)
    return image, label


def color_jitter(image):
    """Apply color jitter (brightness/contrast) to a single-channel image."""
    if not torch.is_tensor(image):
        image = torch.from_numpy(image.astype(np.float32))
    if image.ndim == 2:
        image = image.unsqueeze(0)

    s = 1.0
    jitter = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
    return jitter(image)


# ============================================================
# Transform Classes
# ============================================================
class RandomGenerator(object):
    """
    Standard spatial augmentation pipeline for medical image segmentation.

    Each augmentation is an INDEPENDENT coin flip, so a sample can receive
    multiple augmentations stacked together. The probability of receiving
    NO augmentation at all is 0.5 × 0.5 × 0.7 × 0.8 = 14%, much lower
    than the old if/elif chain (25%).

    Augmentations:
      - Random 90° rotation + flip   (p=0.5)
      - Random continuous rotation    (p=0.5)
      - Random scaling 0.8–1.2×      (p=0.3)
      - Gaussian noise σ=0.01        (p=0.2)

    Parameters
    ----------
    output_size : tuple of int
        (H, W) size to resize all outputs to.
    """

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]

        # --- Independent spatial augmentations ---

        # 1. Random 90° rotation + axis flip (p=0.5)
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)

        # 2. Random continuous rotation ±20° (p=0.5)
        if random.random() > 0.5:
            image, label = random_rotate(image, label)

        # 3. Random scaling (p=0.3)
        if random.random() > 0.7:
            image, label = random_scale(image, label)

        # 4. Additive Gaussian noise — image only (p=0.2)
        if random.random() > 0.8:
            noise = np.random.normal(0, 0.01, image.shape).astype(np.float32)
            image = np.clip(image + noise, 0.0, 1.0)

        # --- Resize to network input size ---
        image = cv2.resize(
            image,
            (self.output_size[1], self.output_size[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        label = cv2.resize(
            label.astype(np.float32),
            (self.output_size[1], self.output_size[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)

        # Convert to tensors — image gets channel dim, label stays (H, W)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label)

        sample = {"image": image, "label": label}
        return sample


class CTATransform(object):
    """
    Transform using CTAugment learned policies for semi-supervised learning.

    Requires the augmentations module to be importable. If CTAugment is not
    available, this class will raise an error at construction time rather
    than silently falling back to no augmentation.
    """

    def __init__(self, output_size, cta):
        if not _CTAUGMENT_AVAILABLE:
            raise RuntimeError(
                "CTATransform requires the augmentations module. "
                "Install CTAugment or use RandomGenerator instead."
            )
        self.output_size = output_size
        self.cta = cta

    def __call__(self, sample, ops_weak, ops_strong):
        image, label = sample["image"], sample["label"]
        image = self.resize(image, is_label=False)
        label = self.resize(label, is_label=True)
        to_tensor = transforms.ToTensor()

        # CTAugment expects PIL-compatible uint8 images
        image_norm = (
            (image * 255).astype(np.uint8)
            if image.max() <= 1.0
            else image.astype(np.uint8)
        )
        pil_image = transforms.ToPILImage()(image_norm)

        # Apply weak + strong augmentations
        image_weak = augmentations.cta_apply(pil_image, ops_weak)
        image_strong = augmentations.cta_apply(image_weak, ops_strong)

        label_aug = augmentations.cta_apply(
            transforms.ToPILImage()(label), ops_weak
        )
        label_aug = to_tensor(label_aug).squeeze(0)
        label_aug = torch.round(255 * label_aug).int()

        image_weak = to_tensor(image_weak).float()
        image_strong = to_tensor(image_strong).float()

        sample = {
            "image_weak": image_weak,
            "image_strong": image_strong,
            "label_aug": label_aug,
        }
        return sample

    def resize(self, image, is_label=False):
        interpolation = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
        return cv2.resize(
            image,
            (self.output_size[1], self.output_size[0]),
            interpolation=interpolation,
        )


class WeakStrongAugment(object):
    """
    Returns weakly and strongly augmented images for semi-supervised methods.

    Weak augmentation: random rotation + flip (spatial only).
    Strong augmentation: weak augmentation + color jitter (intensity).
    """

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]
        image = self.resize(image, is_label=False)
        label = self.resize(label, is_label=True)

        # Weak augmentation: spatial only
        image_weak, label = random_rot_flip(image, label)

        # Strong augmentation: weak + color jitter
        image_strong = color_jitter(image_weak)

        # Convert to tensors
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        image_weak = torch.from_numpy(image_weak.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))

        sample = {
            "image": image,
            "image_weak": image_weak,
            "image_strong": image_strong.float(),
            "label_aug": label,
        }
        return sample

    def resize(self, image, is_label=False):
        interpolation = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
        return cv2.resize(
            image,
            (self.output_size[1], self.output_size[0]),
            interpolation=interpolation,
        )


# ============================================================
# Samplers for Semi-Supervised Learning
# ============================================================
class TwoStreamBatchSampler(Sampler):
    """
    Iterate two sets of indices (labeled + unlabeled).

    An 'epoch' is one pass through the primary (labeled) indices.
    During each epoch, the secondary (unlabeled) indices are cycled
    through as many times as needed via iterate_eternally.
    """

    def __init__(self, primary_indices, secondary_indices,
                 batch_size, secondary_batch_size):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch) in zip(
                grouper(primary_iter, self.primary_batch_size),
                grouper(secondary_iter, self.secondary_batch_size),
            )
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    """
    Yield infinite shuffled permutations of indices.

    NOTE: This uses np.random.permutation, which relies on numpy's global
    RNG. When used with DataLoader(num_workers > 0), each worker must have
    a unique numpy seed — use worker_init_fn() to ensure this.
    """
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    """Collect data into fixed-length chunks."""
    args = [iter(iterable)] * n
    return zip(*args)
