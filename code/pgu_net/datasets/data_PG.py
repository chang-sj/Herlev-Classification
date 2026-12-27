import os
import torch
import torch.utils.data as data
import numpy as np
from PIL import Image
import cv2
import random
from torchvision.datasets.folder import default_loader
# Training labels: 0=background, 1=cytoplasm, 2=large_nucleus, 3=small_nucleus
# (converted from CHAMP -d.bmp: red/dark-blue/blue/gray palette indices)
classes = ['background', 'cytoplasm', 'large_nucleus', 'small_nucleus']
class_weight = torch.FloatTensor([0.1, 0.1, 0.5, 1])
# class_weight = torch.FloatTensor([0.0057471264, 0.0050251, 0.00884955752,1])
# mean = [0.611, 0.506, 0.54]
mean = [0.542046254590341, 0.5084679117219452, 0.612841416154568]
std = [0.16746379338011053, 0.16359859964454457, 0.14249477903428825]
testmean = [0.6170943891910641,0.5133861905981716,0.545347489522038]
teststd = [0.14098655787705194,0.16313775003634445,0.16636559984060037]
class_color = [(0, 0, 0), (0, 255, 0), (255, 0, 0), (0, 0, 255)]
pred_dir0 = './train_pred00/'
def _make_dataset(dir):
    images = []
    names = []
    for root, _, fnames in sorted(os.walk(dir)):
        for fname in fnames:
            # if is_image_file(fname):
                path = os.path.join(root, fname)
                
                item = path
                name = path[-27:]
                # print(name)
                images.append(item)
                names.append(name)
    return images, names

class LabelToLongTensor(object):
    def __call__(self, pic):
        if isinstance(pic, np.ndarray):
            return torch.from_numpy(pic).long()
        # PIL mask -> long tensor (avoid deprecated ByteStorage API)
        return torch.from_numpy(np.array(pic, dtype=np.uint8)).long()

class LabelTensorToPILImage(object):
    def __call__(self, label):
        label = label.unsqueeze(0)
        colored_label = torch.zeros(3, label.size(1), label.size(2)).byte()
        for i, color in enumerate(class_color):
            mask = label.eq(i)
            for j in range(3):
                colored_label[j].masked_fill_(mask, color[j])
        npimg = colored_label.numpy()
        npimg = np.transpose(npimg, (1, 2, 0))
        mode = None
        if npimg.shape[2] == 1:
            npimg = npimg[:, :, 0]
            mode = "L"
        return Image.fromarray(npimg, mode=mode)

class CamVid(data.Dataset):
    def __init__(self, root, split='train', joint_transform=None,
                 transform=None, target_transform=LabelToLongTensor(),
                 download=False,
                 loader=default_loader):
        self.root = root
        assert split in ('train', 'val', 'test')
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.joint_transform = joint_transform
        self.loader = loader
        self.class_weight = class_weight
        self.classes = classes
        self.mean = mean
        self.std = std
        # print(os.path.join(self.root, self.split))
        print(self.split)
        if download:
            self.download()
        self.imgs, self.names = _make_dataset(os.path.join(self.root, self.split))
        # self.scaled_savepath = scaled_savepath

    def __getitem__(self, index):
        path = self.imgs[index]
        img = self.loader(path)
        # print('1',img.size)

        target = Image.open(path.replace(self.split, self.split + 'annot'))
        # i = random.randint(0,100)
        # img.save(os.path.join(pred_dir0, '%r_input.png' % i))
        # 255*target.save(os.path.join(pred_dir0, '%r_gt.png' % i))
        if self.joint_transform is not None:
            # img= self.joint_transform(img)
            img, target = self.joint_transform([img, target])
            # target = self.joint_transform(target)
            # print('1',np.max(img), np.max(target))
        if self.transform is not None:
            img = self.transform(img)
        # name = self.scaled_savepath + self.split + '/' + name
        target = self.target_transform(target)
        # print('1',img.shape, target.shape)
        # print('1',np.max(img), np.max(target))
        return img, target
    def __len__(self):
        return len(self.imgs)
    def download(self):
        raise NotImplementedError
