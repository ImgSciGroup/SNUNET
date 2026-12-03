# -*- coding: utf-8 -*-
"""
Created on Mon Oct 31 23:00:43 2022

@author: Administrator
"""
#TEN 808, 1536
#italy 416, 304
#UK1 472, 832
import numpy as np
import cv2

# dataset = 'UK1'

# pre = cv2.imread('H:\yty\SNUNet\data\\'+dataset+'\pred\image1\pre.tif')
# post = cv2.imread('H:\yty\SNUNet\data\\'+dataset+'\pred\image2\post.tif')
# gt = cv2.imread('H:\yty\SNUNet\data\\'+dataset+'\pred\label\gt.bmp')
#
# pre_new = np.zeros((832,472,3))
# post_new = np.zeros((832,472,3))
# gt_new = np.zeros((832,472,3))
# # img_new = np.zeros((1024,1024,3))
#
# for i in range(pre.shape[0]):
#     for j in range(pre.shape[1]):
#         pre_new[i][j] = pre[i][j]
#         post_new[i][j] = post[i][j]
#         gt_new[i][j] = gt[i][j]
#
#
# cv2.imwrite('H:\yty\SNUNet\data\\'+dataset+'\pred\image1\pre.bmp',pre_new)
# cv2.imwrite('H:\yty\SNUNet\data\\'+dataset+'\pred\image2\post.bmp',post_new)
# cv2.imwrite('H:\yty\SNUNet\data\\'+dataset+'\pred\label\gt.png',gt_new)

dataset = 'TEN'
#A 694 754
#D 593 923
#italy 300 412
#TEN 1534 808
img = cv2.imread('F:\yty\SNUNet\data\\result\\'+dataset+'_CLNet_res.bmp')
# img = cv2.imread("F:\yty\SNUNet\data\italy\pred\\results\italy_DSIFN_res_newNEW.bmp")
img_new = np.zeros((300,412,3))

for i in range(img_new.shape[0]):
    for j in range(img_new.shape[1]):
        img_new[i][j] = img[i][j]

cv2.imwrite('F:\yty\SNUNet\data\\'+dataset+'\pred\\results\\'+dataset+'_CLNet_res_new.bmp', img_new)
# cv2.imwrite("F:\yty\SNUNet\data\italy\pred\\results\italy_DSIFN_res_newNEW.bmp", img_new)
print("ciallo~")