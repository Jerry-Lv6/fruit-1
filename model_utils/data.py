import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import os
import cv2
from torchvision.transforms import transforms, autoaugment
from tqdm import tqdm
import random
from PIL import Image
import matplotlib.pyplot as plt

HW = 224
imagenet_norm = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]

test_transform = transforms.Compose([
    transforms.ToTensor(),
])              # 测试集只需要转为张量

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(HW),
    transforms.RandomHorizontalFlip(),
    autoaugment.AutoAugment(),
    transforms.ToTensor(),
    # transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])                   # 训练集需要做各种变换

class fruitDataset(Dataset):
    def __init__(self, path, mode):
        y = None
        self.transform = None
        self.mode = mode

        # 根据新目录结构修改 pathDict
        pathDict = {
            'train': 'labeled/train',        # 训练有标签
            'train_unl': 'unlabeled',        # 无标签训练集
            'val': 'labeled/val',            # 验证集
            'test': 'labeled/test'           # 测试集
        }
        imgPaths = os.path.join(path, pathDict[mode])

        if mode == 'test':
            x = self._readfile(imgPaths, label=False)
            self.transform = test_transform
        elif mode == 'train':
            x, y = self._readfile(imgPaths, label=True)
            self.transform = train_transform
        elif mode == 'val':
            x, y = self._readfile(imgPaths, label=True)
            self.transform = test_transform
        elif mode == 'train_unl':
            x = self._readfile(imgPaths, label=False)
            self.transform = train_transform

        if y is not None:
            y = torch.LongTensor(y)
        self.x, self.y = x, y

    def __getitem__(self, index):
        orix = self.x[index]

        if self.transform is None:
            xT = torch.tensor(orix).float()
        else:
            xT = self.transform(orix)

        if self.y is not None:
            y = self.y[index]
            return xT, y, orix
        else:
            return xT, orix

    def _readfile(self, path, label=True):
        """读取图片文件，label=True 表示有标签（按子文件夹分类），label=False 表示无标签（直接读所有图片）"""
        if label:
            x, y = [], []
            class_dirs = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))])
            for class_idx, class_dir in enumerate(tqdm(class_dirs, desc=f"Reading labeled {path}")):
                imgDirpath = os.path.join(path, class_dir)
                imglist = os.listdir(imgDirpath)
                xi = np.zeros((len(imglist), HW, HW, 3), dtype=np.uint8)
                yi = np.zeros((len(imglist)), dtype=np.uint8)
                for j, each in enumerate(imglist):
                    imgpath = os.path.join(imgDirpath, each)
                    img = Image.open(imgpath).convert('RGB')
                    img = img.resize((HW, HW))
                    xi[j, ...] = img
                    yi[j] = class_idx
                if class_idx == 0:
                    x = xi
                    y = yi
                else:
                    x = np.concatenate((x, xi), axis=0)
                    y = np.concatenate((y, yi), axis=0)
            print(f'读入有标签数据 {len(x)} 个')
            return x, y
        else:
            imgList = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
            x = np.zeros((len(imgList), HW, HW, 3), dtype=np.uint8)
            for i, each in enumerate(tqdm(imgList, desc=f"Reading unlabeled {path}")):
                imgpath = os.path.join(path, each)
                img = Image.open(imgpath).convert('RGB')
                img = img.resize((HW, HW))
                x[i, ...] = img
            return x

    def __len__(self):
        return len(self.x)


class noLabDataset(Dataset):
    def __init__(self, dataloader, model, device, thres=0.85):
        super(noLabDataset, self).__init__()
        self.model = model
        self.device = device
        self.thres = thres
        x, y = self._model_pred(dataloader)
        if not x:                            # 如果没有，就不启用这个数据集
            self.flag = False
        else:
            self.flag = True
            self.x = np.array(x)
            self.y = torch.LongTensor(y)
        self.transformers = train_transform

    def _model_pred(self, dataloader):
        model = self.model
        device = self.device
        thres = self.thres
        pred_probs = []
        labels = []
        x = []
        y = []
        with torch.no_grad():
            for data in dataloader:
                imgs = data[0].to(device)
                pred = model(imgs)
                soft = torch.nn.Softmax(dim=1)
                pred_p = soft(pred)
                pred_max, preds = pred_p.max(1)
                pred_probs.extend(pred_max.cpu().numpy().tolist())
                labels.extend(preds.cpu().numpy().tolist())

        for index, prob in enumerate(pred_probs):
            if prob > thres:
                x.append(dataloader.dataset[index][1])   # 这里取原始图像（orix）
                y.append(labels[index])
        return x, y

    def __getitem__(self, index):
        x = self.x[index]
        x = self.transformers(x)
        y = self.y[index]
        return x, y

    def __len__(self):
        return len(self.x)


def get_semi_loader(dataloader, model, device, thres):
    semi_set = noLabDataset(dataloader, model, device, thres)
    if semi_set.flag:
        dataloader = DataLoader(semi_set, batch_size=dataloader.batch_size, shuffle=True)
        return dataloader
    else:
        return None


def getDataLoader(path, mode, batchSize):
    assert mode in ['train', 'train_unl', 'val', 'test']
    dataset = fruitDataset(path, mode)
    if mode in ['test', 'train_unl']:
        shuffle = False
    else:
        shuffle = True
    loader = DataLoader(dataset, batchSize, shuffle=shuffle)
    return loader


def samplePlot(dataset, isloader=True, isbat=False, ori=None):
    if isloader:
        dataset = dataset.dataset
    rows = 3
    cols = 3
    num = rows * cols
    datalen = len(dataset)
    randomNum = []
    while len(randomNum) < num:
        temp = random.randint(0, datalen - 1)
        if temp not in randomNum:
            randomNum.append(temp)
    fig, axs = plt.subplots(nrows=rows, ncols=cols, squeeze=False)
    index = 0
    for i in range(rows):
        for j in range(cols):
            ax = axs[i, j]
            if isbat:
                ax.imshow(np.array(dataset[randomNum[index]].cpu().permute(1, 2, 0)))
            else:
                ax.imshow(np.array(dataset[randomNum[index]][0].cpu().permute(1, 2, 0)))
            index += 1
            ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
    plt.show()
    plt.tight_layout()
    if ori is not None:
        fig2, axs2 = plt.subplots(nrows=rows, ncols=cols, squeeze=False)
        index = 0
        for i in range(rows):
            for j in range(cols):
                ax = axs2[i, j]
                if isbat:
                    ax.imshow(np.array(dataset[randomNum[index]][-1]))
                else:
                    ax.imshow(np.array(dataset[randomNum[index]][-1]))
                index += 1
                ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
        plt.show()
        plt.tight_layout()


if __name__ == '__main__':
    print("你运行的是data.py文件")
    filepath = '../fruit-12'
    train_loader = getDataLoader(filepath, 'train', 8)
    for i in range(3):
        samplePlot(train_loader, True, isbat=False, ori=True)
    val_loader = getDataLoader(filepath, 'val', 8)
    for i in range(100):
        samplePlot(val_loader, True, isbat=False, ori=True)