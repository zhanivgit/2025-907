import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
# 读取图像
def deal_image(img_path): 
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) 
    print(img.shape)
    print(img.dtype)
    print(img.size)
    print(type(img))
    cv2.imshow('image', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.imwrite("output.jpg", img)  # 保存图片


# 读取视频
def deal_video(video_path):
    vc=cv2.VideoCapture(video_path)
    if vc.isOpened():
        rval,frame=vc.read()
    else:
        rval=False
    while rval:
        ret,frame=vc.read()
        if not ret:
            break  
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        cv2.imshow("capture",gray)
        if cv2.waitKey(10) & 0xFF == ord('q'):
                break
    vc.release()
    cv2.destroyAllWindows()


# 裁剪图像
def ROI(img_path):
    img=cv2.imread(img_path)
    cat=img[300:800,0:800]
    cv2.imshow("cat",cat)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 图像扩充
def expand_border(img_path):
    topsize=50
    bottomsize=50
    leftsize=50
    rightsize=50
    img=cv2.imread(img_path)
    img1=cv2.copyMakeBorder(img,topsize,bottomsize,leftsize,rightsize,cv2.BORDER_REPLICATE)
    img2=cv2.copyMakeBorder(img,topsize,bottomsize,leftsize,rightsize,cv2.BORDER_REFLECT)
    img3=cv2.copyMakeBorder(img,topsize,bottomsize,leftsize,rightsize,cv2.BORDER_REFLECT_101)
    img4=cv2.copyMakeBorder(img,topsize,bottomsize,leftsize,rightsize,cv2.BORDER_WRAP)
    result = np.hstack((img1, img2, img3, img4))
    cv2.imshow("Result", result)
    cv2.imwrite("expandedcombined.jpg", result)  # 保存结果



#阈值处理
def process_img(img_path):
    img_gray=cv2.imread(img_path,cv2.IMREAD_GRAYSCALE)
    ret,thresh1 = cv2.threshold(img_gray,127,255,cv2.THRESH_BINARY)
    ret,thresh2 = cv2.threshold(img_gray,127,255,cv2.THRESH_BINARY_INV)
    ret,thresh3 = cv2.threshold(img_gray,127,255,cv2.THRESH_TRUNC)
    ret,thresh4 = cv2.threshold(img_gray,127,255,cv2.THRESH_TOZERO)
    ret,thresh5 = cv2.threshold(img_gray,127,255,cv2.THRESH_TOZERO_INV)
    titles = ['Original Image','BINARY','BINARY_INV','TRUNC','TOZERO','TOZERO_INV']
    images = [img_gray, thresh1, thresh2, thresh3, thresh4, thresh5]
    result = np.hstack((images))
    cv2.imshow("Result", result)
    cv2.imwrite("processedcombined.jpg", result)  # 保存结果



#图像平滑处理
def ignore_waves(img_path):
    
    img=cv2.imread(img_path)
    #均值滤波
    blur1=cv2.blur(img,(3,3))   

    #高斯滤波
    Gauss=cv2.GaussianBlur(img,(3,3),1)
    #中值滤波
    median=cv2.medianBlur(img,3)

    #结果展示
    result=np.nstack((img,blur1,Gauss,median))  ##vstack就是竖着拼接，hstack就是横着拼接
    
    cv2.imshow("Result", result)
    cv2.imwrite("ignore_waves.jpg", result)  # 保存结果



#腐蚀
def erode_img(img_path):
    img=cv2.imread(img_path)
    kernel=np.ones((5,5),np.uint8)
    erosion=cv2.erode(img,kernel,iterations=1)
    cv2.imwrite("erosion.jpg", erosion)  # 保存结果
    reslut=np.hstack((img,erosion))
    cv2.imwrite("eroded.jpg", reslut)  # 保存结果



#膨胀
def dilate_img(img_path):
    img=cv2.imread(img_path)
    kernel=np.ones((5,5),np.uint8)
    dilation=cv2.dilate(img,kernel,iterations=1)
    reslut=np.hstack((img,dilation))
    cv2.imshow("Result", reslut)
    cv2.imwrite("dilated.jpg", reslut)  # 保存结果



#开运算和闭运算
def open_close_img(img_path):
    img=cv2.imread(img_path)
    kernel=np.ones((5,5),np.uint8)
    kernel2=np.ones((3,3),np.uint8)
    opening=cv2.morphologyEx(img,cv2.MORPH_OPEN,kernel)   #先腐蚀再膨胀
    closing=cv2.morphologyEx(img,cv2.MORPH_CLOSE,kernel2)   #先膨胀再腐蚀
    reslut=np.hstack((img,opening,closing))
    cv2.imshow("Result", reslut)
    cv2.imwrite("open_close.jpg", reslut)  # 保存结果

#梯度运算  膨胀-腐蚀
def gradient_img(img_path):
    img=cv2.imread(img_path)
    kernel=np.ones((10,10),np.uint8)
    dilate_img=cv2.dilate(img,kernel,iterations=10)
    erode_img=cv2.erode(img,kernel,iterations=10)
    gradient=cv2.morphologyEx(img,cv2.MORPH_GRADIENT,kernel)

    plt.subplot(1,2,1),plt.imshow(img,cmap='gray')
    plt.title('Original Image'), plt.xticks([]), plt.yticks([])

    plt.subplot(1,2,2),plt.imshow(gradient,cmap='gray')
    plt.title('Gradient Image'), plt.xticks([]), plt.yticks([])
    
    plt.show()
    cv2.imwrite("gradient.jpg", gradient)  # 保存结果

#礼帽和黑帽            礼帽：原始-开运算  黑帽：闭运算-原始   开运算：先腐蚀再膨胀  闭运算：先膨胀再腐蚀
def tophat_blackhat_img(img_path):
    img=cv2.imread(img_path)
    kernel=np.ones((5,5),np.uint8)
    tophat=cv2.morphologyEx(img,cv2.MORPH_TOPHAT,kernel)
    blackhat=cv2.morphologyEx(img,cv2.MORPH_BLACKHAT,kernel)
    reslut=np.hstack((img,tophat,blackhat))
    
    plt.subplot(1,3,1),plt.imshow(img,cmap='gray')
    plt.title('Original Image'), plt.xticks([]), plt.yticks([])

    plt.subplot(1,3,2),plt.imshow(tophat,cmap='gray')
    plt.title('Tophat Image'), plt.xticks([]), plt.yticks([])

    plt.subplot(1,3,3),plt.imshow(blackhat,cmap='gray')
    plt.title('Blackhat Image'), plt.xticks([]), plt.yticks([])
    
    plt.show()


#sobel算子
def sobel_img(img_path):
    img=cv2.imread(img_path)
    sobelx=cv2.Sobel(img,cv2.CV_64F,1,0,ksize=3)
    result=np.hstack((img,sobelx))
    cv2.imshow("Result", result)
    cv2.imwrite("sobel.jpg", result)  # 保存结果

def canny_img(img_path):
    img=cv2.imread(img_path)
    canny=cv2.Canny(img,100,200)
    result=np.hstack((img,canny))
    cv2.imwrite("canny.jpg", result)  # 保存结果


def find_contours(img_path):
        img=cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, thresh1 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, hierarchy = cv2.findContours(thresh1, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        draw_img = img.copy()
        res = cv2.drawContours(draw_img, contours, -1, (0, 255, 0), 3)
        cv2.imwrite("contours.jpg", res)  # 保存结果
def template_matching(img_path, template_path):
    # 读取图像和模板
    img = cv2.imread(img_path)
    template = cv2.imread(template_path)
    # 执行模板匹配
    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    threshold = 0.4
    loc = np.where(res >= threshold)
    h, w = template.shape[:2]
    for pt in zip(*loc[::-1]):
        cv2.rectangle(img, pt, (pt[0] + w, pt[1] + h), (0, 255, 0), 2)
    cv2.imwrite("template_match_result.jpg", img)

if __name__ == "__main__":
    template_matching("0.jpg", "1.jpg")
