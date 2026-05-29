import argparse
import logging
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms

# Cấu hình import tương tự như file test
from networks.vision_mamba import MambaUnet as VIM_seg
from config import get_config

# Giả định bạn có các module chuẩn này trong thư mục project
# Nếu chưa có, bạn cần copy từ các repo segmentation (như TransUNet)
try:
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    from utils import DiceLoss
except ImportError:
    print("Cảnh báo: Không tìm thấy thư viện `Synapse_dataset` hoặc `DiceLoss`. Vui lòng đảm bảo bạn có các file này trong project.")

parser = argparse.ArgumentParser()
# 1. Các tham số giống file test
parser.add_argument('--root_path', type=str,
                    default='../data/Synapse', help='Path to dataset root')
parser.add_argument('--exp', type=str,
                    default='Mamba_UNet_Synapse', help='experiment_name')
parser.add_argument('--output_path', type=str,
                    default=os.path.expanduser('~/model_results'),
                    help='Root output directory for results')
parser.add_argument('--model', type=str,
                    default='mambaunet', help='model_name')
parser.add_argument('--num_classes', type=int, default=9,
                    help='output channel of network')
parser.add_argument('--patch_size', type=list, default=[224, 224],
                    help='patch size of network input')

# 2. Các tham số config (Bắt buộc cho get_config)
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
parser.add_argument('--batch_size', type=int, default=24, help='batch_size per gpu')
parser.add_argument('--data-path', type=str, default='')
parser.add_argument('--local_rank', type=int, default=0)

# 3. Các tham số dành riêng cho quá trình Train
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch number to train')
parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')

def trainer_synapse(args, model, snapshot_path):
    # Setup Logging
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # Cấu hình learning parameters
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    max_epochs = args.max_epochs

    # Load dữ liệu Train
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir='./lists/lists_Synapse', split="train",
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=args.patch_size)]))
    
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, 
                             num_workers=8, pin_memory=True, worker_init_fn=worker_init_fn)

    # Khởi tạo Optimizer & Loss func
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    iterator = tqdm(range(max_epochs), ncols=70)
    best_performance = 0.0
    
    max_iterations = max_epochs * len(trainloader)
    iter_num = 0

    # Vòng lặp Training
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            
            outputs = model(image_batch)
            
            # Tính toán Loss
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice
            
            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Cập nhật Learning Rate (Poly LR scheduler)
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            
            if iter_num % 50 == 0:
                logging.info('iteration %d : loss : %f, loss_ce: %f, loss_dice: %f' % 
                             (iter_num, loss.item(), loss_ce.item(), loss_dice.item()))

        # Lưu model mới nhất mỗi 5 epochs
        if epoch_num >= max_epochs - 1 or (epoch_num + 1) % 5 == 0:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("Lưu model: {}".format(save_mode_path))

        # LUÔN lưu 1 file best_model.pth (dựa trên loss train hoặc nếu bạn có tập val)
        # Trong TH này ta ghi đè best_model.pth vào epoch cuối cùng để file Test có thể load được
        if epoch_num >= max_epochs - 1:
            save_best_path = os.path.join(snapshot_path, 'best_model.pth')
            torch.save(model.state_dict(), save_best_path)
            logging.info("Lưu best model để test tại: {}".format(save_best_path))

    iterator.close()
    return "Quá trình Train hoàn tất!"

if __name__ == "__main__':
    args = parser.parse_args()

    # Khởi tạo thư mục giống hệt file Test
    snapshot_path = os.path.join(args.output_path, args.exp)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    # Đặt Seed để đảm bảo tính Deterministic
    if not args.deterministic:
        import torch.backends.cudnn as cudnn
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        import torch.backends.cudnn as cudnn
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # Load Cấu hình & Khởi tạo Model 
    config = get_config(args)
    net = VIM_seg(config, img_size=args.patch_size, num_classes=args.num_classes).cuda()

    # Gọi hàm Train
    trainer_synapse(args, net, snapshot_path)