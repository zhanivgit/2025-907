import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import myutils
img_path = "template.png"
img = cv2.imread(img_path)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 二值化处理
ret, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY_INV)
    # 轮廓检测
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

res = cv2.drawContours(img, contours, -1, (0, 0, 255), 3)

print(len(contours))
contours=myutils.sort_contours(contours,method="left-to-right")[0]
