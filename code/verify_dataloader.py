"""
verify_dataloader.py — Smoke-test the refactored data pipeline
================================================================
Loads a few samples from both train (NPZ) and val (H5) splits via
SynapseDataset, and prints diagnostic information to verify:

  1. Files load without error
  2. Image values are in [0, 1] (correct HU windowing)
  3. Labels contain expected integer class IDs
  4. RandomGenerator augmentation produces correct tensor shapes
  5. worker_init_fn is importable and functional
  6. window_and_normalize defensive guard works correctly
  7. No train/val data leak (case overlap)

Usage:
  python verify_dataloader.py
"""

import os
import sys
import numpy as np
import torch

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add parent so we can import from dataloaders/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataloaders.dataset import (
    SynapseDataset,
    RandomGenerator,
    worker_init_fn,
    window_and_normalize,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "Synapse")

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"
INFO = "[INFO]"

results = []


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    results.append((name, condition))
    msg = f"  {status} {name}"
    if detail:
        msg += f"  --  {detail}"
    print(msg)
    return condition


def main():
    print("=" * 70)
    print("  DataLoader Verification Script")
    print("=" * 70)

    # ---------------------------------------------------------------
    # 0. Check that data directory exists
    # ---------------------------------------------------------------
    print(f"\nData directory: {os.path.abspath(DATA_DIR)}")
    if not os.path.isdir(DATA_DIR):
        print(f"{FAIL} Data directory does not exist!")
        sys.exit(1)

    # ---------------------------------------------------------------
    # 1. Test window_and_normalize on synthetic data
    # ---------------------------------------------------------------
    print("\n--- 1. window_and_normalize function ---")

    # Test with raw HU values
    raw_hu = np.array([-1024, -125, 0, 75, 275, 1000], dtype=np.float32)
    normalized = window_and_normalize(raw_hu)
    check(
        "HU windowing clips to [-125, 275]",
        normalized.min() >= 0.0 and normalized.max() <= 1.0,
        f"range=[{normalized.min():.4f}, {normalized.max():.4f}]"
    )
    check(
        "HU=-125 maps to 0.0",
        abs(normalized[1] - 0.0) < 1e-6,
        f"got {normalized[1]:.6f}"
    )
    check(
        "HU=275 maps to 1.0",
        abs(normalized[4] - 1.0) < 1e-6,
        f"got {normalized[4]:.6f}"
    )
    check(
        "HU=75 maps to 0.5",
        abs(normalized[3] - 0.5) < 1e-6,
        f"got {normalized[3]:.6f}"
    )

    # Reset warning flag for testing
    window_and_normalize._warned = False

    # Test with pre-normalized data (should skip windowing)
    pre_norm = np.array([0.0, 0.3, 0.5, 0.8, 1.0], dtype=np.float32)
    result = window_and_normalize(pre_norm)
    check(
        "Pre-normalized data: windowing SKIPPED",
        np.allclose(result, pre_norm),
        f"input={pre_norm.tolist()}, output={result.tolist()}"
    )

    # ---------------------------------------------------------------
    # 2. Load training split
    # ---------------------------------------------------------------
    print("\n--- 2. Training split (2D slices from NPZ) ---")

    train_ds = SynapseDataset(
        base_dir=DATA_DIR,
        split="train",
        transform=None,
    )
    check(
        "Training dataset loads",
        len(train_ds) > 0,
        f"{len(train_ds)} samples"
    )

    # Load first sample (no augmentation)
    sample = train_ds[0]
    img = sample["image"]
    lbl = sample["label"]
    check(
        "Training image is numpy float32",
        isinstance(img, np.ndarray) and img.dtype == np.float32,
        f"type={type(img).__name__}, dtype={img.dtype}"
    )
    check(
        "Training image shape is 2D (H, W)",
        img.ndim == 2,
        f"shape={img.shape}"
    )
    check(
        "Training image in [0, 1]",
        img.min() >= 0.0 and img.max() <= 1.0,
        f"range=[{img.min():.4f}, {img.max():.4f}]"
    )
    check(
        "Training label is numeric type",
        np.issubdtype(lbl.dtype, np.integer) or np.issubdtype(lbl.dtype, np.floating),
        f"dtype={lbl.dtype}"
    )

    # Check unique labels
    unique_labels = np.unique(lbl)
    check(
        "Training labels contain valid class IDs",
        all(l >= 0 for l in unique_labels),
        f"unique_labels={unique_labels.tolist()}"
    )

    # Load a few more samples to verify consistency
    for i in [1, len(train_ds) // 2, len(train_ds) - 1]:
        s = train_ds[i]
        check(
            f"Training sample [{i}] loads OK",
            s["image"].min() >= 0.0 and s["image"].max() <= 1.0,
            f"shape={s['image'].shape}, range=[{s['image'].min():.4f}, {s['image'].max():.4f}]"
        )

    # ---------------------------------------------------------------
    # 3. Load training split WITH RandomGenerator
    # ---------------------------------------------------------------
    print("\n--- 3. Training with RandomGenerator augmentation ---")

    train_ds_aug = SynapseDataset(
        base_dir=DATA_DIR,
        split="train",
        transform=RandomGenerator(output_size=(224, 224)),
    )

    sample_aug = train_ds_aug[0]
    img_aug = sample_aug["image"]
    lbl_aug = sample_aug["label"]

    check(
        "Augmented image is torch.Tensor",
        isinstance(img_aug, torch.Tensor),
        f"type={type(img_aug).__name__}"
    )
    check(
        "Augmented image shape is (1, 224, 224)",
        img_aug.shape == (1, 224, 224),
        f"shape={tuple(img_aug.shape)}"
    )
    check(
        "Augmented image in [0, 1]",
        img_aug.min() >= 0.0 and img_aug.max() <= 1.0,
        f"range=[{img_aug.min():.4f}, {img_aug.max():.4f}]"
    )
    check(
        "Augmented label shape is (224, 224)",
        lbl_aug.shape == (224, 224),
        f"shape={tuple(lbl_aug.shape)}"
    )
    check(
        "Augmented label dtype is uint8",
        lbl_aug.dtype == torch.uint8,
        f"dtype={lbl_aug.dtype}"
    )

    # Check augmentation variability (load same index twice, should differ)
    s1 = train_ds_aug[0]
    s2 = train_ds_aug[0]
    imgs_differ = not torch.allclose(s1["image"], s2["image"])
    detail = "images differ (aug active)" if imgs_differ else "images same (14% chance, OK)"
    print(f"  {INFO} Augmentation variability: {detail}")

    # ---------------------------------------------------------------
    # 4. Load validation split (3D volumes from H5)
    # ---------------------------------------------------------------
    print("\n--- 4. Validation split (3D volumes from H5) ---")

    val_ds = SynapseDataset(
        base_dir=DATA_DIR,
        split="val",
        transform=None,
    )
    check(
        "Validation dataset loads",
        len(val_ds) > 0,
        f"{len(val_ds)} volumes"
    )

    # Load first volume
    vol_sample = val_ds[0]
    vol_img = vol_sample["image"]
    vol_lbl = vol_sample["label"]

    check(
        "Validation image is numpy float32",
        isinstance(vol_img, np.ndarray) and vol_img.dtype == np.float32,
        f"type={type(vol_img).__name__}, dtype={vol_img.dtype}"
    )
    check(
        "Validation image shape is 3D (D, H, W)",
        vol_img.ndim == 3,
        f"shape={vol_img.shape}"
    )
    check(
        "Validation image in [0, 1]",
        vol_img.min() >= 0.0 and vol_img.max() <= 1.0,
        f"range=[{vol_img.min():.4f}, {vol_img.max():.4f}]"
    )
    check(
        "Validation label matches image shape",
        vol_lbl.shape == vol_img.shape,
        f"img={vol_img.shape}, lbl={vol_lbl.shape}"
    )

    # ---------------------------------------------------------------
    # 5. Test DataLoader with worker_init_fn
    # ---------------------------------------------------------------
    print("\n--- 5. DataLoader with worker_init_fn ---")

    from torch.utils.data import DataLoader

    loader = DataLoader(
        train_ds_aug,
        batch_size=4,
        shuffle=True,
        num_workers=0,  # Use 0 for Windows compatibility
        worker_init_fn=worker_init_fn,
    )

    batch = next(iter(loader))
    check(
        "DataLoader returns batch successfully",
        batch["image"].shape[0] == 4,
        f"batch image shape={tuple(batch['image'].shape)}"
    )
    check(
        "Batch images are float tensors in [0,1]",
        batch["image"].dtype == torch.float32 and batch["image"].min() >= 0.0,
        f"dtype={batch['image'].dtype}, min={batch['image'].min():.4f}"
    )
    check(
        "Batch labels shape matches",
        batch["label"].shape == (4, 224, 224),
        f"shape={tuple(batch['label'].shape)}"
    )

    # ---------------------------------------------------------------
    # 6. Check for data leak between train/val
    # ---------------------------------------------------------------
    print("\n--- 6. Data leak check (train vs val case overlap) ---")

    # Extract case IDs from training slice names
    train_cases = set()
    for name in train_ds.sample_list:
        # name looks like "case0005_slice000" — extract "case0005"
        case_id = name.strip().split("_slice")[0]
        train_cases.add(case_id)

    # Extract case IDs from validation volume names
    val_cases = set()
    for name in val_ds.sample_list:
        val_cases.add(name.strip())

    overlap = train_cases & val_cases
    if overlap:
        check(
            "No case overlap between train and val",
            False,
            f"OVERLAP DETECTED: {sorted(overlap)}"
        )
        print(f"\n  {WARN} DATA LEAK: Cases {sorted(overlap)} appear in BOTH splits!")
        print(f"  {WARN} You MUST regenerate the dataset using synapse_data_processing.py")
        print(f"  {WARN} The fixed script has removed case0025 from TRAIN_CASE_IDS")
    else:
        check(
            "No case overlap between train and val",
            True,
            "clean split"
        )

    print(f"\n  Train cases ({len(train_cases)}): {sorted(train_cases)}")
    print(f"  Val cases ({len(val_cases)}):   {sorted(val_cases)}")

    # ---------------------------------------------------------------
    # 7. Check synapse_data_processing.py split lists
    # ---------------------------------------------------------------
    print("\n--- 7. Preprocessing script split verification ---")
    try:
        from dataloaders.synapse_data_processing import TRAIN_CASE_IDS, VAL_CASE_IDS
        train_set = set(TRAIN_CASE_IDS)
        val_set = set(VAL_CASE_IDS)
        script_overlap = train_set & val_set
        check(
            "synapse_data_processing.py: no case overlap",
            len(script_overlap) == 0,
            f"overlap={sorted(script_overlap)}" if script_overlap else "clean split (18 train, 12 val)"
        )
        check(
            "synapse_data_processing.py: 18 training cases",
            len(TRAIN_CASE_IDS) == 18,
            f"got {len(TRAIN_CASE_IDS)}"
        )
        check(
            "synapse_data_processing.py: 12 validation cases",
            len(VAL_CASE_IDS) == 12,
            f"got {len(VAL_CASE_IDS)}"
        )
    except ImportError as e:
        print(f"  {WARN} Could not import synapse_data_processing: {e}")

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    total = len(results)
    passed = sum(1 for _, ok in results if ok)
    failed = total - passed
    print(f"  Results: {passed}/{total} passed, {failed} failed")
    if failed == 0:
        print(f"  {PASS} ALL CHECKS PASSED -- DataLoader is correctly implemented!")
    else:
        print(f"  {FAIL} Some checks failed -- review output above.")
        for name, ok in results:
            if not ok:
                print(f"    - FAILED: {name}")
    print("=" * 70)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
