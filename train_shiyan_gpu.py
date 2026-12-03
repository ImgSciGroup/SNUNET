from model.SNUModels import SNUNet_ECAM
from model.CDNet import CDNet
from model.CLnet import CLNet
from model.DSIFN import DSIFN, vgg16_base
from utils.dataset import ISBI_Loader
from torch import optim
import torchvision.transforms as Transforms
import torch.utils.data as data
import time
import glob
import cv2
from utils.Evaluation import Evaluation
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from utils.EvaluationNew import Index
from torchsummary import  summary
import Transforms as myTransforms
import torch.nn.functional as F
from args import args


def BCEDiceLoss(inputs, targets):
    # print(inputs.shape, targets.shape)
    bce = F.binary_cross_entropy(inputs, targets)
    inter = (inputs * targets).sum()
    eps = 1e-5
    dice = (2 * inter + eps) / (inputs.sum() + targets.sum() + eps)
    # print(bce.item(), inter.item(), inputs.sum().item(), dice.item())
    return bce + 1 - dice
#D 0.0001
#CNLnet A 0.0001
def train_net(net, device, data_path, epochs=300, lr=0.001, ModelName= args.dataset+'_lr0.001_DSINet_'):
    # 加载数据集
    batch_size = 3
    isbi_dataset = ISBI_Loader(data_path=data_path, transform=Transforms.ToTensor())
    train_loader = data.DataLoader(dataset=isbi_dataset, batch_size=batch_size, shuffle=False)
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    scheduler1 = torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[10, 20, 30, 40, 50, 60, 70, 80, 90,100,110,120,130,140,150,160,170,180,190,200,210,220,230,240,250,260,270,280,290],gamma=0.9)
    f_loss = open('train_loss.txt', 'w')
    epoch_list = []
    loss_list = []
    f_time = open('train_time.txt', 'w')
    starttime = time.time()
    x = args.loss_weight
    for epoch in range(1, epochs + 1):
        net.train()
        # 训练模式
        best_loss = float('inf')
        # 按照batch_size开始训练
        num = int(0)
        sum_loss = 0
        times = 1
        # starttime = time.time()

        print('============epoch = ' + str(epoch) + '============')
        for image1, image2, label in train_loader:
            optimizer.zero_grad()
            # 将数据拷贝到device中
            image1 = image1.to(device=device)
            image2 = image2.to(device=device)
            label = label.to(device=device)
            pred = net(image1, image2)
            #x1_out = np.array(x1_out, dtype=np.float32)
            #total_loss2 = criterion1(x1_out, label)
            # total_loss1 = BCEDiceLoss(x1_out, label)
            # total_loss = total_loss1
            
                
            CE = nn.BCEWithLogitsLoss()
            loss_ = CE(pred, label)

            times += 1
            sum_loss += float(loss_)

            # 保存loss值最小的网络参数
            if loss_ < best_loss:
                best_loss = loss_

            loss_.backward()
            optimizer.step()

            num += 1
        # learning rate delay
        scheduler1.step()
        loss_list.append(sum_loss / times)
        epoch_list.append(epoch)

        if epoch % 10 == 0:

            if epoch > 0:
                with torch.no_grad():
                    mOA, IoU = val(net, device, epoch)
                    #         # best_F1 = F1
                    print(str(epoch) + ':::::OA=''' + str(float('%2f' % (mOA))) + ':::::mIoU=' + str(
                        float('%2f' % (IoU))))
                    modelpath = str(ModelName) + '_epoch' + str(
                        epoch) + '_mIoU_' + str(
                        float('%2f' % IoU)) + '.pth'
                    torch.save(net.state_dict(), modelpath)

    endtime = time.time()
    print(endtime - starttime)

    f_time.close()
    print(epoch_list)
    print(loss_list)
    for i in range(len(loss_list)):
        f_loss.write(str(loss_list[i]) + '\n')
    plt.title("Model loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.plot(epoch_list, loss_list)
    plt.savefig("loss.png")
    plt.show()
    f_loss.close()


def val(net1, device, epoc):
    net1.eval()
    '''homogeneity'''
    tests1_path = glob.glob('./data/'+args.dataset+'/pred/image1/*.bmp')
    tests2_path = glob.glob('./data/'+args.dataset+'/pred/image2/*.bmp')
    label_path = glob.glob('./data/'+args.dataset+'/pred/label/*.png')
    '''heterogeneity'''
    # tests1_path = glob.glob('./data/' + args.dataset + '/pred/image1/*.tif')
    # tests2_path = glob.glob('./data/' + args.dataset + '/pred/image2/*.tif')
    # label_path = glob.glob('./data/' + args.dataset + '/pred/label/*.bmp')
    trans = Transforms.Compose([Transforms.ToTensor()])
    TPSum = 0
    TNSum = 0
    FPSum = 0
    FNSum = 0
    C_Sum_or = 0
    UC_Sum_or = 0
    num = 0
    val_acc = open('val_acc.txt', 'a')
    val_acc.write('===============================' + 'epoch=' + str(epoc) + '==============================\n')
    for tests1_path, tests2_path, label_path in zip(tests1_path, tests2_path,  label_path):
        num += 1
        # 读取图片
        test1_img = cv2.imread(tests1_path)
        test2_img = cv2.imread(tests2_path)
        label_img = cv2.imread(label_path)
        #    label_edge = cv2.imread(label_edge)
        label_img = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
        #        label_img = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
        test1_img = trans(test1_img)
        test2_img = trans(test2_img)
        #    label_edge = trans(label_edge)
        test1_img = test1_img.unsqueeze(0)
        test2_img = test2_img.unsqueeze(0)
        #    label_edge = label_edge.unsqueeze(0)
        test1_img = test1_img.to(device=device, dtype=torch.float32)
        test2_img = test2_img.to(device=device, dtype=torch.float32)
        #     label_edge = label_edge.to(device=device, dtype=torch.float32)
        # 使用网络参数，输出预测结果

        # $  DI_image_pred = torch.sub(test1_img, test2_img)
        out1= net1(test1_img, test2_img)

        # 提取结果
        pred = np.array(out1.data.cpu()[0])[0]
        # 处理结果
        pred[pred >= 0.5] = 255
        pred[pred < 0.5] = 0
        monfusion_matrix = Evaluation(label=label_img, pred=pred)
        TP, TN, FP, FN, c_num_or, uc_num_or = monfusion_matrix.ConfusionMatrix()
        TPSum += TP
        TNSum += TN
        FPSum += FP
        FNSum += FN
        C_Sum_or += c_num_or
        UC_Sum_or += uc_num_or

        Indicators = Index(TPSum, TNSum, FPSum, FNSum, C_Sum_or, UC_Sum_or)
        IoU, c_IoU, uc_IoU = Indicators.IOU_indicator()
        OA, Precision, Recall, F1 = Indicators.ObjectExtract_indicators()
        print("OA=", str(float('%4f' % OA)), "^^^^^", "mIoU=", str(float('%4f' % IoU)), "^^^^^", "c_mIoU=",
              str(float('%4f' % c_IoU)), "^^^^^", "uc_mIoU=", str(float('%4f' % uc_IoU)), "^^^^^", "Precision=",
              str(float('%4f' % Precision)), "^^^^^", "Recall=", str(float('%4f' % Recall)), "^^^^^", "mF1=",
              str(float('%4f' % F1)))
        val_acc.write('mIou = ' + str(float('%2f' % IoU)) + ',' + 'c_mIoU = ' +
                      str(float('%2f' % (c_IoU))) + ',' +
                      'uc_mIoU = ' + str(float('%2f' % (uc_IoU))) + ',' +
                      'F1 = ' + str(float('%2f' % (F1))) + '\n')
    Indicators2 = Index(TPSum, TNSum, FPSum, FNSum, C_Sum_or, UC_Sum_or)
    OA, Precision, Recall, F1 = Indicators2.ObjectExtract_indicators()
    IoU, c_IoU, uc_IoU = Indicators2.IOU_indicator()
    return OA, IoU


if __name__ == '__main__':
    # 选择设备，有cuda用cuda，没有就用cpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #device =  'cpu'

    # net = SNUNet_ECAM()
    # net = CDNet()
    # net = CLNet()
    net1 = vgg16_base()
    net = DSIFN(net1, net1)
    net.to(device=device)
    # 指定训练集地址，开始训练
    data_path = './data/'+args.dataset+'/train/'+str(args.bili)
    train_net(net, device, data_path)