import cv2
import easyocr

# 初始化 OCR 识别器
# en 表示识别英文，你也可以添加中文: ['ch_sim', 'en']
reader = easyocr.Reader(['en'])

# 加载图像
image_path = "1.png"
img = cv2.imread(image_path)

# 使用 EasyOCR 进行识别
# allowlist=['0123456789'] 限制只识别数字
results = reader.readtext(img, allowlist='0123456789')

# 处理结果
extracted_numbers = ""
for (bbox, text, prob) in results:
    # text 是识别出的文本
    # prob 是置信度
    if prob > 0.75:
        print(f"识别结果: {text}, 置信度: {prob:.2f}")
        extracted_numbers += text


