import argparse
import logging
import os
import shutil
import sys

import h5py
import numpy as np
import SimpleITK as sitk
import torch
from medpy import metric
from scipy.ndimage import zoom
from tqdm import tqdm

from networks.vision_mamba import MambaUnet as VIM_seg
from config import get_config

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/Synapse', help='Path to dataset root')
parser.add_argument('--test_data_dir', type=str,
                    default='test_vol_h5', help='Subfolder name containing test h5 files')
parser.add_argument('--test_list', type=str,
                    default=None, help='Path to test.list file (auto-detect if None)')
parser.add_argument('--h5_suffix', type=str,
                    default='.npy.h5', help='Suffix of h5 files (e.g. .npy.h5 or .h5)')
parser.add_argument('--exp', type=str,
                    default='Mamba_UNet_Synapse', help='experiment_name (must match training)')
parser.add_argument('--output_path', type=str,
                    default=os.path.expanduser('~/model_results'),
                    help='Root output directory for results (default: ~/model_results)')
parser.add_argument('--model', type=str,
                    default='mambaunet', help='model_name')
parser.add_argument('--num_classes', type=int, default=9,
                    help='output channel of network')
parser.add_argument('--patch_size', type=list, default=[224, 224],
                    help='patch size of network input')

# Config args required by get_config
parser.add_argument('--cfg', type=str,
                    default='configs/vmamba_tiny.yaml', help='path to config file')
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
parser.add_argument('--batch-size', type=int, default=4)
parser.add_argument('--data-path', type=str, default='')
parser.add_argument('--local_rank', type=int, default=0)

# Synapse organ names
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


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif pred.sum() == 0 and gt.sum() == 0:
        return 1.0, 0.0
    else:
        return 0.0, 0.0


def test_single_volume(case, net, test_save_path, FLAGS):
    """Test a single 3D volume (stack of 2D slices)."""
    h5_path = os.path.join(FLAGS.root_path, FLAGS.test_data_dir,
                           case + FLAGS.h5_suffix)
    h5f = h5py.File(h5_path, 'r')
    image = h5f['image'][:]
    label = h5f['label'][:]
    prediction = np.zeros_like(label)

    for ind in range(image.shape[0]):
        slice_data = image[ind, :, :]
        x, y = slice_data.shape[0], slice_data.shape[1]
        slice_resized = zoom(slice_data,
                             (FLAGS.patch_size[0] / x,
                              FLAGS.patch_size[1] / y), order=0)
        input_tensor = torch.from_numpy(slice_resized).unsqueeze(
            0).unsqueeze(0).float().cuda()

        with torch.no_grad():
            out_main = net(input_tensor)
            out = torch.argmax(torch.softmax(out_main, dim=1),
                               dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / FLAGS.patch_size[0],
                              y / FLAGS.patch_size[1]), order=0)
            prediction[ind] = pred

    # Calculate metrics per class
    metric_list = []
    for i in range(1, FLAGS.num_classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))

    # Save predictions as nii.gz
    if test_save_path is not None:
        img_itk = sitk.GetImageFromArray(image.astype(np.float32))
        img_itk.SetSpacing((1, 1, 10))
        prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
        prd_itk.SetSpacing((1, 1, 10))
        lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
        lab_itk.SetSpacing((1, 1, 10))
        sitk.WriteImage(prd_itk, test_save_path + case + "_pred.nii.gz")
        sitk.WriteImage(img_itk, test_save_path + case + "_img.nii.gz")
        sitk.WriteImage(lab_itk, test_save_path + case + "_gt.nii.gz")

    return metric_list


def Inference(FLAGS):
    # ============================================================
    # 1. Setup paths - everything inside ../result/<exp>/
    # ============================================================
    result_path = os.path.join(FLAGS.output_path, FLAGS.exp)

    # Predictions folder
    test_save_path = os.path.join(result_path, "predictions/")
    if os.path.exists(test_save_path):
        shutil.rmtree(test_save_path)
    os.makedirs(test_save_path)

    # Test log folder
    test_log_path = os.path.join(result_path, "test_log_/")
    os.makedirs(test_log_path, exist_ok=True)

    # ============================================================
    # 2. Load test list
    # ============================================================
    if FLAGS.test_list is not None:
        test_list_path = FLAGS.test_list
    else:
        # Auto-detect: look in root_path first, then home directory
        candidates = [
            os.path.join(FLAGS.root_path, 'test.list'),
            os.path.expanduser('~/test.list'),
        ]
        test_list_path = None
        for c in candidates:
            if os.path.exists(c):
                test_list_path = c
                break
        if test_list_path is None:
            print("ERROR: Cannot find test.list! Use --test_list to specify.")
            return None

    with open(test_list_path, 'r') as f:
        image_list = f.readlines()
    image_list = sorted([item.strip().split(".")[0]
                         for item in image_list if item.strip()])
    print("Found {} test cases from: {}".format(len(image_list), test_list_path))

    # ============================================================
    # 3. Load model
    # ============================================================
    config = get_config(FLAGS)
    net = VIM_seg(config, img_size=FLAGS.patch_size,
                  num_classes=FLAGS.num_classes).cuda()

    # Try to load best_model.pth from result directory
    model_path = os.path.join(result_path, 'best_model.pth')
    if not os.path.exists(model_path):
        # Fallback: try old naming convention
        model_path = os.path.join(result_path,
                                  '{}_best_model.pth'.format(FLAGS.model))
    if not os.path.exists(model_path):
        print("ERROR: Model not found at {}".format(model_path))
        print("Make sure you have trained the model first!")
        return None

    print("Loading model from: {}".format(model_path))
    net.load_state_dict(torch.load(model_path))
    net.eval()
    print("Model loaded successfully!")

    # ============================================================
    # 4. Run inference
    # ============================================================
    metric_list = []
    for case in tqdm(image_list, desc="Testing"):
        metric_i = test_single_volume(case, net, test_save_path, FLAGS)
        metric_list.append(metric_i)

    metric_array = np.array(metric_list)  # shape: [N_cases, N_classes-1, 2]

    # ============================================================
    # 5. Print and save results
    # ============================================================
    results_lines = []
    results_lines.append("=" * 50)
    results_lines.append("       KET QUA TEST SYNAPSE")
    results_lines.append("       Experiment: {}".format(FLAGS.exp))
    results_lines.append("       Model: {}".format(model_path))
    results_lines.append("=" * 50)

    for i in range(1, FLAGS.num_classes):
        organ_name = ORGAN_NAMES.get(i, 'Class_{}'.format(i))
        dice_mean = np.mean(metric_array[:, i-1, 0])
        hd95_mean = np.mean(metric_array[:, i-1, 1])
        line = "{:15s}: Dice={:.4f} | HD95={:.2f}".format(
            organ_name, dice_mean, hd95_mean)
        results_lines.append(line)

    results_lines.append("-" * 50)
    mean_dice = np.mean(metric_array[:, :, 0])
    mean_hd95 = np.mean(metric_array[:, :, 1])
    results_lines.append(
        "MEAN           : Dice={:.4f} | HD95={:.2f}".format(
            mean_dice, mean_hd95))
    results_lines.append("=" * 50)

    # Print to console
    result_text = "\n".join(results_lines)
    print("\n" + result_text)

    # Save to test_log_ folder
    test_result_file = os.path.join(test_log_path, "test_results.txt")
    with open(test_result_file, 'w') as f:
        f.write(result_text + "\n")
    print("\n-> Ket qua test da duoc luu tai: {}".format(test_result_file))

    # Save per-case details
    detail_file = os.path.join(test_log_path, "per_case_details.txt")
    with open(detail_file, 'w') as f:
        f.write("Case\t" + "\t".join(
            ["{}_Dice\t{}_HD95".format(
                ORGAN_NAMES.get(i, 'C{}'.format(i)),
                ORGAN_NAMES.get(i, 'C{}'.format(i)))
             for i in range(1, FLAGS.num_classes)]) + "\n")
        for idx, case in enumerate(image_list):
            line = case
            for i in range(FLAGS.num_classes - 1):
                line += "\t{:.4f}\t{:.2f}".format(
                    metric_array[idx, i, 0], metric_array[idx, i, 1])
            f.write(line + "\n")
    print("-> Chi tiet tung case da luu tai: {}".format(detail_file))

    print("\n-> Toan bo file ket qua .nii.gz da duoc xuat tai:")
    print("   {}".format(test_save_path))

    return metric_array


if __name__ == '__main__':
    FLAGS = parser.parse_args()
    metric = Inference(FLAGS)
