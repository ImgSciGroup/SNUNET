import cv2

img  = cv2.imread('D:\\train_new\\label\\0.bmp')
img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
k = 0
p = 0


for i in range(img.shape[0]):
    for j in range(img.shape[1]):
        if img[i][j] == 0:
            k += 1
        if img[i][j] == 255:
            p += 1

print(k, p)
