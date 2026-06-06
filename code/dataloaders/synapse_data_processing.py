"""
synapse_data_processing.py — Synapse Multi-Organ CT Preprocessing
=================================================================
Converts raw Synapse NIfTI volumes into the 2D-slice / 3D-volume format
expected by the Mamba-UNet training and testing pipelines.

Processing pipeline:
  1. Read raw NIfTI image + label (Hounsfield Units)
  2. Apply abdominal CT windowing: clip to [-125, 275] HU
  3. Normalize to [0, 1]  →  (x - (-125)) / (275 - (-125))
  4. Save training cases as 2D .npz slices   → train_npz/
  5. Save validation cases as 3D .npy.h5 volumes → test_vol_h5/
  6. Generate train_slices.txt listing all training slice names

Usage:
  python synapse_data_processing.py \
      --raw_dir  /path/to/RawData/Training \
      --out_dir  /path/to/data/Synapse

The raw Synapse dataset is expected to have:
    <raw_dir>/img/imgXXXX.nii.gz
    <raw_dir>/label/labelXXXX.nii.gz
"""

import argparse
import glob
import os
import sys

# pyrefly: ignore [missing-import]
import h5py
import numpy as np
# pyrefly: ignore [missing-import]
import SimpleITK as sitk


# ============================================================
# Standard Synapse train / val split (18 train + 12 val = 30)
# ============================================================
TRAIN_CASE_IDS = [
    "0005", "0006", "0007", "0009", "0010",
    "0021", "0023", "0024", "0026", "0027",
    "0028", "0030", "0031", "0033", "0034",
    "0037", "0039", "0040",
]

VAL_CASE_IDS = [
    "0001", "0002", "0003", "0004", "0008",
    "0022", "0025", "0029", "0032", "0035",
    "0036", "0038",
]


def window_and_normalize(volume: np.ndarray,
                         min_hu: float = -125.0,
                         max_hu: float = 275.0) -> np.ndarray:
    """
    Applies standard abdominal CT Hounsfield Unit windowing, then
    normalizes pixel intensities to the [0, 1] range.

    Parameters
    ----------
    volume : np.ndarray
        Raw CT volume in Hounsfield Units (typically int16 or float32).
    min_hu : float
        Lower bound of the HU window (default -125, soft tissue lower).
    max_hu : float
        Upper bound of the HU window (default  275, soft tissue upper).

    Returns
    -------
    np.ndarray
        Float32 array with values in [0.0, 1.0].
    """
    volume = np.clip(volume, min_hu, max_hu)
    volume = (volume - min_hu) / (max_hu - min_hu)
    return volume.astype(np.float32)


def process_training_cases(raw_dir: str, out_dir: str) -> list:
    """
    Process the 18 training volumes into 2D .npz slices.

    Returns
    -------
    slice_names : list[str]
        List of all slice basenames (without .npz extension),
        e.g. ["case0005_slice000", "case0005_slice001", ...].
    """
    npz_dir = os.path.join(out_dir, "train_npz")
    os.makedirs(npz_dir, exist_ok=True)

    all_slice_names = []
    total_slices = 0

    for case_id in TRAIN_CASE_IDS:
        img_path = os.path.join(raw_dir, "img", f"img{case_id}.nii.gz")
        lbl_path = os.path.join(raw_dir, "label", f"label{case_id}.nii.gz")

        if not os.path.exists(img_path):
            print(f"[WARN] Image not found, skipping: {img_path}")
            continue
        if not os.path.exists(lbl_path):
            print(f"[WARN] Label not found, skipping: {lbl_path}")
            continue

        # Read NIfTI volumes
        image = sitk.GetArrayFromImage(sitk.ReadImage(img_path))   # (D, H, W)
        label = sitk.GetArrayFromImage(sitk.ReadImage(lbl_path))   # (D, H, W)

        if image.shape != label.shape:
            print(f"[ERROR] Shape mismatch for case {case_id}: "
                  f"image={image.shape}, label={label.shape}. Skipping.")
            continue

        # Apply HU windowing + normalization
        image = window_and_normalize(image)

        print(f"  case{case_id}: shape={image.shape}, "
              f"range=[{image.min():.4f}, {image.max():.4f}]")

        # Save each axial slice as a separate .npz file
        for slice_idx in range(image.shape[0]):
            slice_name = f"case{case_id}_slice{slice_idx:03d}"
            npz_path = os.path.join(npz_dir, f"{slice_name}.npz")

            np.savez_compressed(
                npz_path,
                image=image[slice_idx],     # (H, W) float32 in [0, 1]
                label=label[slice_idx],     # (H, W) integer class labels
            )
            all_slice_names.append(slice_name)
            total_slices += 1

    print(f"\n[TRAIN] Saved {total_slices} slices from "
          f"{len(TRAIN_CASE_IDS)} cases → {npz_dir}")
    return all_slice_names


def process_validation_cases(raw_dir: str, out_dir: str) -> list:
    """
    Process the 12 validation volumes into full 3D .npy.h5 files.

    Returns
    -------
    vol_names : list[str]
        List of volume basenames, e.g. ["case0001", "case0002", ...].
    """
    h5_dir = os.path.join(out_dir, "test_vol_h5")
    os.makedirs(h5_dir, exist_ok=True)

    vol_names = []

    for case_id in VAL_CASE_IDS:
        img_path = os.path.join(raw_dir, "img", f"img{case_id}.nii.gz")
        lbl_path = os.path.join(raw_dir, "label", f"label{case_id}.nii.gz")

        if not os.path.exists(img_path):
            print(f"[WARN] Image not found, skipping: {img_path}")
            continue
        if not os.path.exists(lbl_path):
            print(f"[WARN] Label not found, skipping: {lbl_path}")
            continue

        # Read NIfTI volumes
        image = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
        label = sitk.GetArrayFromImage(sitk.ReadImage(lbl_path))

        if image.shape != label.shape:
            print(f"[ERROR] Shape mismatch for case {case_id}: "
                  f"image={image.shape}, label={label.shape}. Skipping.")
            continue

        # Apply HU windowing + normalization
        image = window_and_normalize(image)

        vol_name = f"case{case_id}"
        h5_path = os.path.join(h5_dir, f"{vol_name}.npy.h5")

        print(f"  {vol_name}: shape={image.shape}, "
              f"range=[{image.min():.4f}, {image.max():.4f}]")

        with h5py.File(h5_path, "w") as f:
            f.create_dataset("image", data=image, compression="gzip")
            f.create_dataset("label", data=label, compression="gzip")

        vol_names.append(vol_name)

    print(f"\n[VAL] Saved {len(vol_names)} volumes → {h5_dir}")
    return vol_names


def write_split_files(out_dir: str,
                      train_slices: list,
                      val_volumes: list) -> None:
    """Write train_slices.txt and val.txt split manifest files."""
    # train_slices.txt — one slice name per line
    train_txt = os.path.join(out_dir, "train_slices.txt")
    with open(train_txt, "w") as f:
        for name in sorted(train_slices):
            f.write(name + "\n")
    print(f"[SPLIT] Wrote {len(train_slices)} entries → {train_txt}")

    # val.txt — one volume name per line
    val_txt = os.path.join(out_dir, "val.txt")
    with open(val_txt, "w") as f:
        for name in sorted(val_volumes):
            f.write(name + "\n")
    print(f"[SPLIT] Wrote {len(val_volumes)} entries → {val_txt}")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess raw Synapse NIfTI volumes for Mamba-UNet training."
    )
    parser.add_argument(
        "--raw_dir", type=str, required=True,
        help="Path to raw Synapse data root containing img/ and label/ subdirs. "
             "Example: /path/to/RawData/Training"
    )
    parser.add_argument(
        "--out_dir", type=str, required=True,
        help="Output directory for processed data. "
             "Example: /path/to/data/Synapse"
    )
    parser.add_argument(
        "--min_hu", type=float, default=-125.0,
        help="Lower bound of HU window (default: -125)"
    )
    parser.add_argument(
        "--max_hu", type=float, default=275.0,
        help="Upper bound of HU window (default: 275)"
    )
    args = parser.parse_args()

    # Validate raw directory structure
    img_dir = os.path.join(args.raw_dir, "img")
    lbl_dir = os.path.join(args.raw_dir, "label")
    if not os.path.isdir(img_dir):
        print(f"[ERROR] Image directory not found: {img_dir}")
        print("Expected structure: <raw_dir>/img/imgXXXX.nii.gz")
        sys.exit(1)
    if not os.path.isdir(lbl_dir):
        print(f"[ERROR] Label directory not found: {lbl_dir}")
        print("Expected structure: <raw_dir>/label/labelXXXX.nii.gz")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 60)
    print("  Synapse Multi-Organ CT Preprocessing")
    print(f"  Raw data  : {args.raw_dir}")
    print(f"  Output    : {args.out_dir}")
    print(f"  HU Window : [{args.min_hu}, {args.max_hu}]")
    print("=" * 60)

    # --- Process training cases (18 volumes → 2D slices) ---
    print("\n--- Processing TRAINING cases (2D slices) ---")
    train_slices = process_training_cases(args.raw_dir, args.out_dir)

    # --- Process validation cases (12 volumes → 3D HDF5) ---
    print("\n--- Processing VALIDATION cases (3D volumes) ---")
    val_volumes = process_validation_cases(args.raw_dir, args.out_dir)

    # --- Write split files ---
    print("\n--- Writing split files ---")
    write_split_files(args.out_dir, train_slices, val_volumes)

    print("\n" + "=" * 60)
    print("  DONE!")
    print(f"  Training slices : {len(train_slices)}")
    print(f"  Validation vols : {len(val_volumes)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
