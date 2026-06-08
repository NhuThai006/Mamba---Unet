"""
Script chia lai du lieu train/val cho Mamba-UNet tren tap Synapse.

Xu ly:
  1. Doi ten val.txt cu (chua test list bi dat nham) -> test_list.txt
  2. Gop train_slices.txt + val.txt cu -> 18 case
  3. Chia: 14 case dau -> train_slices.txt moi
          4 case cuoi -> val.txt moi

Ket qua trong data/Synapse/:
  - train_slices.txt : 14 case (training)
  - val.txt          : 4 case  (validation)
  - test_list.txt    : giu nguyen (testing)
"""

import os
from collections import OrderedDict

# -- Duong dan --
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "Synapse")
TRAIN_FILE = os.path.join(BASE_DIR, "train_slices.txt")
VAL_FILE = os.path.join(BASE_DIR, "val.txt")
TEST_FILE = os.path.join(BASE_DIR, "test_list.txt")

# -- Buoc 1: Doc val.txt cu truoc khi doi ten --
val_old_lines = []
if os.path.exists(VAL_FILE):
    with open(VAL_FILE, "r") as f:
        val_old_lines = [line.strip() for line in f if line.strip()]

# -- Buoc 2: Doi ten val.txt cu -> test_list.txt --
if os.path.exists(VAL_FILE) and not os.path.exists(TEST_FILE):
    os.rename(VAL_FILE, TEST_FILE)
    print(f"[OK] Da doi ten val.txt -> test_list.txt ({len(val_old_lines)} dong)")
elif os.path.exists(TEST_FILE):
    print(f"[INFO] test_list.txt da ton tai, bo qua buoc doi ten.")

# -- Buoc 3: Doc train_slices.txt hien tai --
with open(TRAIN_FILE, "r") as f:
    train_lines = [line.strip() for line in f if line.strip()]

# -- Buoc 4: Gop tat ca slice (train cu + val cu) --
all_lines = train_lines + val_old_lines

# -- Buoc 5: Nhan dien cac case (giu thu tu xuat hien) --
case_slices = OrderedDict()
for line in all_lines:
    case_id = line[:8]  # Tien to 8 ky tu, vd: "case0005"
    case_slices.setdefault(case_id, []).append(line)

cases = list(case_slices.keys())
num_cases = len(cases)

print(f"\n{'='*55}")
print(f"  Tong so case tim thay : {num_cases}")
print(f"  Tong so slice         : {len(all_lines)}")
print(f"  Danh sach case        : {cases}")
print(f"{'='*55}")

if num_cases != 18:
    print(f"\n[WARN] Ky vong 18 case, nhung tim thay {num_cases}!")
    print(f"       Script van tiep tuc chia {num_cases - 4} train / 4 val.")

# -- Buoc 6: Chia train (14 case dau) + val (4 case cuoi) --
NUM_VAL = 4
NUM_TRAIN = num_cases - NUM_VAL
train_cases = cases[:NUM_TRAIN]
val_cases = cases[NUM_TRAIN:]

train_slices = []
for c in train_cases:
    train_slices.extend(case_slices[c])

val_slices = []
for c in val_cases:
    val_slices.extend(case_slices[c])

# -- Buoc 7: Ghi file --
with open(TRAIN_FILE, "w", newline="\n") as f:
    f.write("\n".join(train_slices) + "\n")

with open(VAL_FILE, "w", newline="\n") as f:
    f.write("\n".join(val_slices) + "\n")

# -- Buoc 8: In log ket qua --
print(f"\n{'-'*55}")
print(f"  TRAIN ({NUM_TRAIN} cases):")
for c in train_cases:
    print(f"    {c} : {len(case_slices[c]):>4} slices")
print(f"    {'-'*30}")
print(f"    Tong : {len(train_slices):>4} slices")

print(f"\n  VAL ({NUM_VAL} cases):")
for c in val_cases:
    print(f"    {c} : {len(case_slices[c]):>4} slices")
print(f"    {'-'*30}")
print(f"    Tong : {len(val_slices):>4} slices")
print(f"{'-'*55}")

print(f"\n  Kiem tra: {len(train_slices)} + {len(val_slices)} = "
      f"{len(train_slices) + len(val_slices)} "
      f"(goc: {len(all_lines)})")

print(f"\n[OK] Hoan tat! Da ghi:")
print(f"    - {TRAIN_FILE}")
print(f"    - {VAL_FILE}")
print(f"    - {TEST_FILE} (giu nguyen)")
