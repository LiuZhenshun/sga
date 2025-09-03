import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import pdb
import tqdm

from dataset.CramedDataset import CramedDataset
# from dataset.VGGSoundDataset import VGGSound
from dataset.dataset import AVDataset
from models.basic_model import AVClassifier
from models.unimodels import ImageFeatureExtractor, AudioFeatureExtractor
from models.loss import sga_loss, ada_sga_loss
from utils.utils import setup_seed, weight_init


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='CREMAD', type=str,
                        help='VGGSound, KineticSound, CREMAD, AVE')

    parser.add_argument('--fps', default=1, type=int)
    parser.add_argument('--use_video_frames', default=3, type=int)
    parser.add_argument('--audio_path', default='D:/datasets/crema-d-mirror/AudioWAV', type=str)
    parser.add_argument('--visual_path', default='D:/datasets/crema-d-mirror/', type=str)
    parser.add_argument('--slot', default='ada', type=str, choices=['ada', 'fixed'])
    parser.add_argument('--method', default='sga', type=str)

    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--epochs', default=50, type=int)

    parser.add_argument('--optimizer', default='sgd', type=str, choices=['sgd', 'adam'])
    parser.add_argument('--learning_rate', default=0.001, type=float, help='initial learning rate')
    parser.add_argument('--lr_decay_step', default=70, type=int, help='where learning rate decays')
    parser.add_argument('--lr_decay_ratio', default=0.1, type=float, help='decay coefficient')

    parser.add_argument('--modulation_starts', default=0, type=int, help='where modulation begins')
    parser.add_argument('--modulation_ends', default=50, type=int, help='where modulation ends')
    parser.add_argument('--alpha', default=0.5, type=float, help='alpha in OGM-GE')

    parser.add_argument('--ckpt_path', default="./ckpt_sga", type=str, help='path to load trained models')
    parser.add_argument('--output', default="./ckpt_sga", type=str, help='path to save trained models')
    parser.add_argument('--mode', default="train", type=str, help='turn on train mode')

    parser.add_argument('--use_tensorboard', default=False, type=bool, help='whether to visualize')
    parser.add_argument('--tensorboard_path', type=str, help='path to save tensorboard logs')

    parser.add_argument('--random_seed', default=0, type=int)
    parser.add_argument('--gpu_ids', default='0, 1', type=str, help='GPU ids')

    return parser.parse_args()


def train_epoch(args, epoch, model, device, dataloader, optimizer, scheduler, writer=None):
    criterion = nn.CrossEntropyLoss()

    model.train()
    print("Start training ... ")

    _loss = 0
    _loss_a = 0
    _loss_v = 0

    for step, (spec, image, sample, label) in  enumerate(tqdm.tqdm(dataloader)):

        spec = spec.to(device)
        image = image.to(device)
        label = label.to(device)
        sample = sample.to(device)

        optimizer.zero_grad()

        out, slots_m, slots_v, slots_a, out_a, out_v = model(sample, spec.unsqueeze(1).float(), image.float())
        
        if args.method == "sga":
            if args.slot == "ada":
                loss_con = ada_sga_loss(slots_m, slots_v, slots_a)
            else:
                loss_con = sga_loss(slots_m, slots_v, slots_a)
        else:
            loss_con = 0

        
        loss = criterion(out, label)
        loss_v = criterion(out_v, label)
        loss_a = criterion(out_a, label)
        loss = loss_con + loss_v + loss_a +loss
        loss.backward()
        optimizer.step()

        _loss += loss.item()
        _loss_a += loss_a.item()
        _loss_v += loss_v.item()

    scheduler.step()

    return _loss / len(dataloader), _loss_a / len(dataloader), _loss_v / len(dataloader)


def valid(args, model, device, dataloader):
    softmax = nn.Softmax(dim=1)

    if args.dataset == 'VGGSound':
        n_classes = 309
    elif args.dataset == 'KineticSound':
        n_classes = 31
    elif args.dataset == 'CREMAD':
        n_classes = 6
    elif args.dataset == 'AVE':
        n_classes = 28
    else:
        raise NotImplementedError('Incorrect dataset name {}'.format(args.dataset))

    with torch.no_grad():
        model.eval()
        # TODO: more flexible
        num = [0.0 for _ in range(n_classes)]
        acc = [0.0 for _ in range(n_classes)]
        acc_a = [0.0 for _ in range(n_classes)]
        acc_v = [0.0 for _ in range(n_classes)]

        for step, (spec, image, sample, label) in enumerate(tqdm.tqdm(dataloader)):

            spec = spec.to(device)
            image = image.to(device)
            label = label.to(device)
            sample = sample.to(device)

            out, slots_m, slots_v, slots_a, out_a, out_v  = model(sample, spec.unsqueeze(1).float(), image.float())

            prediction = softmax(out)
            pred_v = softmax(out_v)
            pred_a = softmax(out_a)

            for i in range(image.shape[0]):

                ma = np.argmax(prediction[i].cpu().data.numpy())
                v = np.argmax(pred_v[i].cpu().data.numpy())
                a = np.argmax(pred_a[i].cpu().data.numpy())
                num[label[i]] += 1.0

                #pdb.set_trace()
                if np.asarray(label[i].cpu()) == ma:
                    acc[label[i]] += 1.0
                if np.asarray(label[i].cpu()) == v:
                    acc_v[label[i]] += 1.0
                if np.asarray(label[i].cpu()) == a:
                    acc_a[label[i]] += 1.0

    return sum(acc) / sum(num), sum(acc_a) / sum(num), sum(acc_v) / sum(num)


def main():
    args = get_arguments()
    print(args)

    setup_seed(args.random_seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids
    gpu_ids = list(range(torch.cuda.device_count()))

    device = torch.device('cuda:0')

    model = AVClassifier(args)

    model.apply(weight_init)
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, args.lr_decay_step, args.lr_decay_ratio)

    if args.dataset == 'VGGSound':
        train_dataset = VGGSound(args, mode='train')
        test_dataset = VGGSound(args, mode='test')
    elif args.dataset == 'KineticSound':
        train_dataset = AVDataset(args, mode='train')
        test_dataset = AVDataset(args, mode='test')
    elif args.dataset == 'CREMAD':
        train_dataset = CramedDataset(args, mode='train')
        test_dataset = CramedDataset(args, mode='test')
    elif args.dataset == 'AVE':
        train_dataset = AVDataset(args, mode='train')
        test_dataset = AVDataset(args, mode='test')
    else:
        raise NotImplementedError('Incorrect dataset name {}! '
                                  'Only support VGGSound, KineticSound and CREMA-D for now!'.format(args.dataset))

    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, num_workers=4, pin_memory=True)

    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=4, pin_memory=True)

    if args.mode == "train":

        best_acc = 0.0

        for epoch in range(args.epochs):

            print('Epoch: {}: '.format(epoch))

            if args.use_tensorboard:

                writer_path = os.path.join(args.tensorboard_path, args.dataset)
                if not os.path.exists(writer_path):
                    os.mkdir(writer_path)
                writer = SummaryWriter(os.path.join(writer_path, log_name))

                batch_loss, batch_loss_a, batch_loss_v = train_epoch(args, epoch, model, device,
                                                                     train_dataloader, optimizer, scheduler)
                acc, acc_a, acc_v = valid(args, model, device, test_dataloader)

                writer.add_scalars('Loss', {'Total Loss': batch_loss,
                                            'Audio Loss': batch_loss_a,
                                            'Visual Loss': batch_loss_v}, epoch)

                writer.add_scalars('Evaluation', {'Total Accuracy': acc,
                                                  'Audio Accuracy': acc_a,
                                                  'Visual Accuracy': acc_v}, epoch)

            else:
                batch_loss, batch_loss_a, batch_loss_v = train_epoch(args, epoch, model, device,
                                                                     train_dataloader, optimizer, scheduler)
                acc, acc_a, acc_v  = valid(args, model, device, test_dataloader)

            if acc > best_acc:
                best_acc = float(acc)

                if not os.path.exists(args.output):
                    os.mkdir(args.output)

                model_name = 'best_model_of_dataset_{}_{}_alpha_{}_' \
                             'optimizer_{}_modulate_starts_{}_ends_{}_' \
                             'epoch_{}_acc_{}.pth'.format(args.dataset,
                                                          args.modulation,
                                                          args.alpha,
                                                          args.optimizer,
                                                          args.modulation_starts,
                                                          args.modulation_ends,
                                                          epoch, acc)

                saved_dict = {'saved_epoch': epoch,
                              'alpha': args.alpha,
                              'acc': acc,
                              'model': model.state_dict(),
                              'optimizer': optimizer.state_dict(),
                              'scheduler': scheduler.state_dict()}

                save_dir = os.path.join(args.output, model_name)

                torch.save(saved_dict, save_dir)
                
                with open(os.path.join(args.output, "training_log.txt"), "a") as f:
                    f.write('The best model has been saved at {}.\n'.format(save_dir))
                    f.write("Loss: {:.3f}, Acc: {:.3f}\n".format(batch_loss, acc))
                    f.write("Audio Acc: {:.3f}, Visual Acc: {:.3f} \n".format(acc_a, acc_v))
            else:
                with open(os.path.join(args.output, "training_log.txt"), "a") as f:
                    f.write("Loss: {:.3f}, Acc: {:.3f}, Best Acc: {:.3f}\n".format(batch_loss, acc, best_acc))
                    f.write("Audio Acc: {:.3f}, Visual Acc: {:.3f} \n".format(acc_a, acc_v))

    else:
        loaded_dict = torch.load(args.ckpt_path)
        state_dict = loaded_dict['model']
        optimizer = loaded_dict['optimizer']
        scheduler = loaded_dict['scheduler']

        model.load_state_dict(state_dict)
        print('Trained model loaded!')

        # batch_loss, batch_loss_a, batch_loss_v = train_epoch(args, 0, model, device,
        #                                                              train_dataloader, optimizer, scheduler)

       
        acc, acc_a, acc_v  = valid(args, model, device, test_dataloader)
        print('Valid Accuracy: {}'.format(acc))


if __name__ == "__main__":
    main()
