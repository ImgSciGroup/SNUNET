from utils.Evaluation import Evaluation
from utils.EvaluationNew import Index
import torchvision.transforms as Transforms
import time
import glob
import cv2
import numpy as np
import torch
from model.SNUModels import SNUNet_ECAM
from model.CDNet import CDNet
from model.CLnet import CLNet
from model.DSIFN import DSIFN, vgg16_base
from args import args

if __name__ == "__main__":
    print('Starting test...')
    # 选择设备，有cuda用cuda，没有就用cpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载网络，图片3通道，分类为1。
    # Net = SiamUnet_conc(input_nbr=3, label_nbr=1)
    # Net = SNUNet_ECAM()
    # Net = CDNet()
    # Net = CLNet()
    net1 = vgg16_base()
    Net = DSIFN(net1, net1)
    # Net = Unet(input_nbr=6, label_nbr=1)
    model_name = 'DSIFN'
    # 将网络拷贝到device
    Net.to(device=device)

    # 加载模型参数
    Net.load_state_dict(torch.load('./'+'italy_lr0.001_DSINet__epoch200_mIoU_86.532011'+'.pth', map_location=device))

    # 测试模式mcm
    Net.eval()

    trans = Transforms.Compose([Transforms.ToTensor()])
    # 读取所有图片路径
    tests1_path = glob.glob('./data/' + args.dataset + '/pred/image1/*.bmp')
    tests2_path = glob.glob('./data/' + args.dataset + '/pred/image2/*.bmp')

    label_path = glob.glob('./data/' + args.dataset + '/pred/label/*.png')
    # 遍历所有图片
    num = 1
    TPSum = 0
    TNSum = 0
    FPSum = 0
    FNSum = 0
    C_Sum_or = 0
    UC_Sum_or = 0
    f_acc = open('test_acc.txt', 'w')
    f_time = open('test_time.txt', 'w')
   # print(len(tests1_path))
    j = 'TFI-GR_bat8_213ian7215s_lr=1e-3_lrdecay =1e-5'
    i = 'cmi_213ian7215s'#pros_3less_epoch100_example_lrdecay=1e-5_10iter_bat4_5ratio_CPU_test_171dian2694s
    for tests1_path, tests2_path, label_path in zip(tests1_path, tests2_path, label_path):
        starttime = time.time()
        # 保存结果地址
        #print('***************************')
        # save_res_path = '.' + tests1_path.split('.')[1] + '_res.bmp'
        # save_res_path = save_res_path.replace('pred', 'result')
        #name = tests1_path.split('/')[4].split('\\')[1].split('.')[0]
        save_res_path1 = './data/result/'+ args.dataset + '_' + model_name + '_res.bmp'
        save_res_path2 = './data/result/'+ args.dataset + '_' + model_name + '_cmi.bmp'
        #j+=1
        # 读取图片
        test1_img = cv2.imread(tests1_path)
        test2_img = cv2.imread(tests2_path)
        label_img = cv2.imread(label_path)
        label_img = cv2.cvtColor(label_img,cv2.COLOR_BGR2GRAY)

        test1_img = trans(test1_img)
        test2_img = trans(test2_img)

        test1_img = test1_img.unsqueeze(0)
        test2_img = test2_img.unsqueeze(0)

        test1_img = test1_img.to(device=device, dtype=torch.float32)
        test2_img = test2_img.to(device=device, dtype=torch.float32)

        # 将tensor拷贝到device中：有gpu就拷贝到gpu，否则就拷贝到cpu
        # 预测
        # 使用网络参数，输出预测结果
        pred_Img = Net(test1_img, test2_img)
        # 提取结果
        #pred1 = torch.sigmoid(pred_Img)
        #print(pred1.type)
        pred = np.array(pred_Img.data.cpu()[0])[0]
        pred[pred >= 0.5] = 255
        pred[pred < 0.5] = 0
        cv2.imwrite(save_res_path1, pred)

        # pred_cmi = torch.sigmoid(pred_Img)
        pred_cmi = np.array(pred_Img.data.cpu()[0])[0]
        pred_cmi1 = np.uint8(pred_cmi * 255)
        cv2.imwrite(save_res_path2, pred_cmi1)
        # 保存图片
      #  i+=1

        #cv2.imwrite(save_res_path2, pred1)
        endtime = time.time()
        if num == 0:
            f_time.write('each pair images time\n')
        f_time.write(str(num)+','+str(starttime)+','+str(endtime)+','+str(float('%2f' % (starttime-endtime))) + '\n')
        # 评价精度
        monfusion_matrix = Evaluation(label=label_img, pred=pred)
       # print(monfusion_matrix)
        TP, TN, FP, FN, c_num_or, uc_num_or = monfusion_matrix.ConfusionMatrix()
        TPSum += TP
        TNSum += TN
        FPSum += FP
        FNSum += FN
        C_Sum_or += c_num_or
        UC_Sum_or += uc_num_or
        # 保存验证集loss和accuracy
        if num == 1:
            f_acc.write('=================================================================================\n')
            f_acc.write('|Note: (num, FileName, TP, TN, FP, FN)|\n')
            f_acc.write('|Note: (ACC: FileName, OA, FA, MA, TE, mIoU, c_IoU, uc_IoU, Precision, Recall, F1)|\n')
            f_acc.write('=================================================================================\n')

        f_acc.write(str(num) + ',' + '.tif' + ',' + str(TP) + ',' + str(TN) + ',' +
                    str(FP) + ',' + str(FN) + '\n')

        num += 1
        if num % 10 == 0:
            Indicators = Index(TPSum, TNSum, FPSum, FNSum, C_Sum_or, UC_Sum_or)
            IoU, c_IoU, uc_IoU = Indicators.IOU_indicator()
            OA, Precision, Recall, F1 = Indicators.ObjectExtract_indicators()
            FA, MA, TE = Indicators.CD_indicators()

            print("OA=", str(float('%4f' % OA)), "^^^^^", "mIoU=", str(float('%4f' % IoU)), "^^^^^", "c_mIoU=", str(float('%4f' % c_IoU)), "^^^^^", "uc_mIoU=", str(float('%4f' % uc_IoU)), "^^^^^", "Precision=",
                  str(float('%4f' % Precision)), "^^^^^", "Recall=", str(float('%4f' % Recall)), "^^^^^", "mF1=", str(float('%4f' % F1)))

    Indicators = Index(TPSum, TNSum, FPSum, FNSum, C_Sum_or, UC_Sum_or)
    IoU, c_IoU, uc_IoU = Indicators.IOU_indicator()
    OA, Precision, Recall, F1 = Indicators.ObjectExtract_indicators()
    FA, MA, TE = Indicators.CD_indicators()
    print("OA=", str(float('%4f' % OA)), "^^^^^", "mIoU=", str(float('%4f' % IoU)), "^^^^^", "c_mIoU=",
          str(float('%4f' % c_IoU)), "^^^^^", "uc_mIoU=", str(float('%4f' % uc_IoU)), "^^^^^", "Precision=",
          str(float('%4f' % Precision)), "^^^^^", "Recall=", str(float('%4f' % Recall)), "^^^^^", "mF1=",
          str(float('%4f' % F1)))
    f_acc.write('==========================================================================================================\n')
    f_acc.write('|SumConfusionMatrix:|  TP   |   TN   |  FP  |  FN   |\n')
    f_acc.write('|SumConfusionMatrix:|' + str(TPSum) + '|' + str(TNSum) + '|' + str(FPSum) + '|' + str(FNSum) + '|\n')
    f_acc.write('==========================================================================================================\n')
    f_acc.write('|TotalAcc:|   OA   |   FA   |   MA    |  TE   |  mIoU   |  c_IoU  | uc_IoU  |Precision| Recall  |   F1    |\n')
    f_acc.write('|TotalAcc:|' + str(float('%4f' % OA)) + '|' + str(float('%4f' % FA)) + '|' + str(float('%4f' % MA)) + '|' + str(float('%4f' % TE))
                + '|' + str(float('%4f' % IoU)) + '|' + str(float('%4f' % c_IoU)) + '|' + str(float('%4f' % uc_IoU)) + '|' +
                str(float('%4f' % Precision)) + '|' + str(float('%4f' % Recall)) + '|' + str(float('%4f' % F1)) + '|\n')
    f_acc.write(
        '==========================================================================================================\n')
    f_acc.close()
    f_time.close()