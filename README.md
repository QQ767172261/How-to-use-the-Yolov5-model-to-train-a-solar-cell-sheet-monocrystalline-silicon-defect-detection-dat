如何使用Yolov5模型训练太阳能电池片单晶硅缺陷检测数据集   通过训练的太阳能电池片单晶硅缺陷检测数据集权重建立基于YOLOv5的模型用于太阳能电池片单晶硅缺陷检测
@[toc]

5类太阳能电池片单晶硅缺陷检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2d58a239d7254d7fb0f6fe1864eaf344.png)


通过工业CCD相机自行采集
拥有图像1108张，图片大小是600x600
图像类别数是5个类别
可支持VOC格式和YOLO格式
目前YOLOv5s识别的map50为0.781
![数据集是原始数据集，未做任何清晰化处理](https://i-blog.csdnimg.cn/direct/404977f9d6a64c1daf304e987bf58d39.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/62cbf06a421c4a8b8939230b68d68584.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1e5aad821ea34b19969e66ef0077904b.png)
基于YOLOv5的模型用于太阳能电池片单晶硅缺陷检测，![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6e31171c4fba40208c6f716628f68056.png)


按照以下步骤进行操作：数据集准备与预处理、划分数据集、创建`data.yaml`文件、环境搭建、模型训练、推理与部署、性能评估以及模型导出。以下是每个步骤的详细指南和代码示例。
仅供参考学习。
### 1. 数据集准备与预处理

假设数据集结构如下：

```
solarCellDataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

#### 标注文件转换
如果你的标注是VOC格式，需要将其转换为YOLO格式。可以使用Python脚本来完成这个任务：

```python
import xml.etree.ElementTree as ET
import os

def convert_voc_to_yolo(voc_file, img_width, img_height):
    tree = ET.parse(voc_file)
    root = tree.getroot()
    
    yolo_lines = []
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        bbox_2d = [int(float(x.text)) for x in obj.find('bndbox')]
        x_min, y_min, x_max, y_max = bbox_2d
        
        # 转换为中心点坐标及归一化
        x_center = (x_min + x_max) / 2 / img_width
        y_center = (y_min + y_max) / 2 / img_height
        width = (x_max - x_min) / img_width
        height = (y_max - y_min) / img_height
        
        class_id = classes.index(class_name)
        yolo_lines.append(f"{class_id} {x_center} {y_center} {width} {height}\n")
    
    return ''.join(yolo_lines)

# 示例调用
classes = ['scratch', 'hot_spot', 'black_border', 'other_defect1', 'other_defect2']
img_width, img_height = 600, 600
voc_file = 'path/to/your/voc.xml'
output_dir = 'path/to/output/dir'

yolo_content = convert_voc_to_yolo(voc_file, img_width, img_height)
with open(os.path.join(output_dir, os.path.basename(voc_file).replace('.xml', '.txt')), 'w') as file:
    file.write(yolo_content)
```

### 2. 划分数据集

因为数据集这边，总共有1108张图片，其中80%作为训练集，20%作为验证集。可以手动或编写脚本进行划分：

```python
import os
import random
import shutil

source_images_dir = 'solarCellDataset/images'
source_labels_dir = 'solarCellDataset/labels'

train_images_dir = 'solarCellDataset/images/train'
val_images_dir = 'solarCellDataset/images/val'
train_labels_dir = 'solarCellDataset/labels/train'
val_labels_dir = 'solarCellDataset/labels/val'

os.makedirs(train_images_dir, exist_ok=True)
os.makedirs(val_images_dir, exist_ok=True)
os.makedirs(train_labels_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)

image_files = [f for f in os.listdir(source_images_dir) if f.endswith('.jpg')]
random.shuffle(image_files)

split_point = int(len(image_files) * 0.8)

for i, image_file in enumerate(image_files):
    label_file = image_file.replace('.jpg', '.txt')
    
    if i < split_point:
        shutil.move(os.path.join(source_images_dir, image_file), os.path.join(train_images_dir, image_file))
        shutil.move(os.path.join(source_labels_dir, label_file), os.path.join(train_labels_dir, label_file))
    else:
        shutil.move(os.path.join(source_images_dir, image_file), os.path.join(val_images_dir, image_file))
        shutil.move(os.path.join(source_labels_dir, label_file), os.path.join(val_labels_dir, label_file))
```

### 3. 创建 `data.yaml` 文件

在项目根目录下创建 `data.yaml` 文件：

```yaml
train: ./solarCellDataset/images/train
val: ./solarCellDataset/images/val

nc: 5
names: ['scratch', 'hot_spot', 'black_border', 'other_defect1', 'other_defect2']
```

### 4. 环境搭建

安装必要的依赖：

```bash
pip install ultralytics
```

### 5. 模型训练

开始训练模型：

```bash
yolo task=detect mode=train model=yolov5s.pt data=path/to/data.yaml epochs=100 imgsz=600 batch=16
```

### 6. 推理与部署

使用训练好的模型对新的图像进行预测：

```bash
yolo task=detect mode=predict model=path/to/best.pt source=path/to/test/images
```

### 7. 性能评估

在验证集上评估模型性能：

```bash
yolo task=detect mode=val model=path/to/best.pt data=path/to/data.yaml
```

### 8. 模型导出

导出模型以供后续部署使用（如ONNX格式）：

```bash
yolo export model=path/to/best.pt format=onnx
```

### 完整代码示例

这里提供了一个简化的完整代码示例，涵盖了从数据准备到模型导出的主要步骤：

```python
# 数据集划分代码
import os
import random
import shutil

def split_dataset(source_images_dir, source_labels_dir, train_images_dir, val_images_dir, train_labels_dir, val_labels_dir):
    os.makedirs(train_images_dir, exist_ok=True)
    os.makedirs(val_images_dir, exist_ok=True)
    os.makedirs(train_labels_dir, exist_ok=True)
    os.makedirs(val_labels_dir, exist_ok=True)

    image_files = [f for f in os.listdir(source_images_dir) if f.endswith('.jpg')]
    random.shuffle(image_files)
    split_point = int(len(image_files) * 0.8)

    for i, image_file in enumerate(image_files):
        label_file = image_file.replace('.jpg', '.txt')
        
        if i < split_point:
            shutil.move(os.path.join(source_images_dir, image_file), os.path.join(train_images_dir, image_file))
            shutil.move(os.path.join(source_labels_dir, label_file), os.path.join(train_labels_dir, label_file))
        else:
            shutil.move(os.path.join(source_images_dir, image_file), os.path.join(val_images_dir, image_file))
            shutil.move(os.path.join(source_labels_dir, label_file), os.path.join(val_labels_dir, label_file))

# 调用函数
split_dataset(
    'solarCellDataset/images',
    'solarCellDataset/labels',
    'solarCellDataset/images/train',
    'solarCellDataset/images/val',
    'solarCellDataset/labels/train',
    'solarCellDataset/labels/val'
)

# 训练模型命令
# yolo task=detect mode=train model=yolov5s.pt data=path/to/data.yaml epochs=100 imgsz=600 batch=16

# 推理命令
# yolo task=detect mode=predict model=path/to/best.pt source=path/to/test/images

# 性能评估命令
# yolo task=detect mode=val model=path/to/best.pt data=path/to/data.yaml

# 导出模型命令
# yolo export model=path/to/best.pt format=onnx
```

根据训练好的YOLOv5权重建立一个深度学习单晶硅缺陷检测系统，涉及多个步骤，包括环境设置、模型加载、推理过程的实现以及系统的部署。以下是详细的步骤和代码示例，九个学科。

### 1. 环境搭建

首先，确保你的环境中安装了必要的依赖库。可以使用以下命令安装Ultralytics YOLOv5和其他需要的库：

```bash
pip install ultralytics
```

### 2. 加载预训练模型

使用训练好的权重文件（如`best.pt`）来初始化模型。这里假设你已经完成了模型训练，并保存了最佳权重。

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('path/to/your/best.pt')
```

### 3. 实现推理过程

编写代码以加载待检测的图像，并使用模型进行预测。下面是一个简单的例子：

```python
import cv2

def detect_defects(image_path):
    # 加载图像
    img = cv2.imread(image_path)
    
    # 使用模型进行预测
    results = model(img)  # 返回的结果包含边界框、置信度等信息
    
    # 遍历每个检测结果
    for result in results:
        boxes = result.boxes  # 获取所有检测到的对象的边界框
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), box.cls.item()]
            print(f"Detected defect at ({x1}, {y1}) - ({x2}, {y2}), Confidence: {confidence}, Class ID: {class_id}")
            
            # 在原图上绘制边界框（可选）
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    
    # 显示结果图像（可选）
    cv2.imshow('Defect Detection', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

### 4. 系统部署

将这个检测系统部署到生产环境中，你可以考虑以下几种方式：

- **Web服务**：使用Flask或Django等框架创建一个Web服务，通过API接收图片并返回检测结果。
- **本地应用**：如果目标用户是内部团队或特定设备，可以直接打包成桌面应用程序。
- **云端解决方案**：利用云服务提供商（如AWS, Azure）提供的计算资源，构建基于容器（如Docker）的微服务架构。

#### 示例：使用Flask部署为Web服务

首先，安装Flask：

```bash
pip install flask
```

然后，创建一个简单的Flask应用：

```python
from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes))
    
    # 转换为适合YOLO模型输入的格式
    img_array = np.array(img)
    
    # 使用模型进行预测
    results = model(img_array)
    
    # 处理结果...
    detections = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), box.cls.item()]
            detections.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': confidence,
                'class_id': int(class_id)
            })
    
    return jsonify(detections)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

这样，你就有了一个基本的单晶硅缺陷检测系统，可以通过上传图片至指定端点来进行缺陷检测。


