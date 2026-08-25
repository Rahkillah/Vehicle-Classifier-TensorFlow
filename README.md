# Vehicle Classifier - TensorFlow

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19+-FF6F00?style=for-the-badge&logo=tensorflow)](https://www.tensorflow.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=for-the-badge&logo=opencv)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)


## Project Overview

This application performs binary image classification to automatically differentiate between motorcycles and cars using two deep learning approaches:

- Custom CNN: Convolutional neural network built from scratch
- MobileNetV2: Transfer learning with pre-trained ImageNet weights

The application provides real-time detection via webcam and batch testing on images.

## Objectives

- Classify images into 2 categories: Motorcycles and Cars
- Compare performance between custom CNN and transfer learning
- Provide a simple and intuitive command-line interface
- Enable real-time detection through webcam
- Deliver modular, professional, and easily extensible code

## Project Structure
```bash
vehicle-classifier-tensorflow/
├── main.py                     # Main entry point
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── config/                     # Configuration
│   ├── __init__.py
│   └── settings.py             # Global parameters
│
├── core/                       # Core functionality
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and preparation
│   ├── model_builder.py        # Model construction
│   ├── trainer.py              # Training and saving
│   └── predictor.py            # Prediction on images
│
├── utils/                      # Utilities
│   ├── __init__.py
│   ├── dataset_cleaner.py      # Dataset cleaning
│   ├── image_utils.py          # Image processing
│   └── visualization.py        # Results visualization
│
├── models/                     # Saved models
│   ├── model_cnn.keras         # Trained CNN Custom
│   └── model_mobilenet.keras   # Trained MobileNetV2
│
├── dataset/                    # Training data
│   ├── motos/                  # Motorcycle images
│   └── voitures/               # Car images
│
├── test_images/                # Test images
│
└── logs/                       # TensorBoard logs
```

## Features

### 1. Model Training
- MobileNetV2 training (default)
- Custom CNN training (optional)
- Both models training simultaneously
- Data augmentation (anti-overfitting)
- Early stopping to prevent overfitting
- Automatic model saving

### 2. Image Testing
- Batch prediction on image folder
- Single image testing
- Confidence score and status display
- Unknown filtering (confidence < 70 percent)

### 3. Real-Time Detection
- Webcam video capture
- Real-time prediction
- Class and confidence display
- Model selection visualization
- Switch between CNN and MobileNetV2

## Prerequisites

- Python 3.8 or higher
- TensorFlow 2.19 or higher
- OpenCV 4.8 or higher (optional, for webcam)
- RAM: 8 GB minimum (16 GB recommended)
- GPU: Recommended for training (optional)

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/vehicle-classifier-tensorflow.git
cd vehicle-classifier-tensorflow
```

### 2. Create Virtual Environment (Recommended)

Windows:
```bash
python -m venv venv
venv\Scripts\activate
```
Linux/Kali:
```bash
python3 -m venv venv
source venv/bin/activate
```
### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
### 4. Prepare Dataset

Create the following folder structure:
```bash
dataset/
├── motos/
│   ├── moto1.jpg
│   ├── moto2.jpg
│   └── ...
└── voitures/
    ├── voiture1.jpg
    ├── voiture2.jpg
    └── ...
```
Note: Images will be automatically resized to 224x224 pixels.

## Usage

### Main Commands

| Command | Description |
|---------|-------------|
| python main.py train | Train MobileNetV2 (default) |
| python main.py train --model cnn | Train Custom CNN |
| python main.py train --model all | Train both models |
| python main.py test | Test with MobileNetV2 on test_images/ |
| python main.py test --model cnn | Test with Custom CNN on test_images/ |
| python main.py test image.jpg | Test specific image with MobileNetV2 |
| python main.py test image.jpg --model cnn | Test specific image with Custom CNN |
| python main.py webcam | Real-time detection with MobileNetV2 |
| python main.py webcam --model cnn | Real-time detection with Custom CNN |
| python main.py all | Run all (train + test + webcam) with MobileNetV2 |
| python main.py all --model all | Run all with both models |

### Usage Examples

#### 1. Train MobileNetV2 Model (Recommended)

Train MobileNetV2 (default)
```bash
python main.py train
```
Result: models/model_mobilenet.keras

#### 2. Train Custom CNN

Train only Custom CNN
```bash
python main.py train --model cnn
```
Result: models/model_cnn.keras

#### 3. Train Both Models

Train both CNN and MobileNetV2
```bash
python main.py train --model all
```
Result: models/model_cnn.keras and models/model_mobilenet.keras

#### 4. Test on Image Folder

Test with MobileNetV2 (default)
```bash
python main.py test
```
Test with Custom CNN
```bash
python main.py test --model cnn
```
#### 5. Test Specific Image

Test image with MobileNetV2
```bash
python main.py test test_images/image1.jpg
```
Test image with Custom CNN
```bash
python main.py test test_images/image1.jpg --model cnn
```
#### 6. Real-Time Detection

Webcam with MobileNetV2 (default)
```bash
python main.py webcam
```
Webcam with Custom CNN
```bash
python main.py webcam --model cnn
```
Press 'q' to quit

#### 7. Full Execution

Run all with MobileNetV2
```bash
python main.py all
```
Run all with both models
```bash
python main.py all --model all
```
## Models Architecture

### 1. Custom CNN (14 layers)

| Layer | Type | Parameters |
|-------|------|------------|
| 1 | Input (224x224x3) | - |
| 2 | Data Augmentation | 0 |
| 3 | Rescaling [0,1] | 0 |
| 4 | Conv2D 32 (3x3) | 896 |
| 5 | MaxPooling 2x2 | 0 |
| 6 | Conv2D 64 (3x3) | 18,496 |
| 7 | MaxPooling 2x2 | 0 |
| 8 | Conv2D 128 (3x3) | 73,856 |
| 9 | MaxPooling 2x2 | 0 |
| 10 | Dropout 40% | 0 |
| 11 | Flatten | 0 |
| 12 | Dense 128 | ~2.1M |
| 13 | Dropout 30% | 0 |
| 14 | Dense 1 (Sigmoid) | 129 |

Total parameters: ~2.2 million (all trainable)

### 2. MobileNetV2 (Transfer Learning, 159 layers)

| Layer | Type | Parameters |
|-------|------|------------|
| 1 | Input (224x224x3) | - |
| 2 | Data Augmentation | 0 |
| 3 | Rescaling [-1,1] | 0 |
| 4-157 | MobileNetV2 (frozen) | 2,257,984 |
| 158 | GlobalAveragePooling2D | 0 |
| 159 | Dense 128 | 16,512 |
| 160 | Dropout 30% | 0 |
| 161 | Dense 1 (Sigmoid) | 129 |

Total parameters: 2,274,625 (16,641 trainable)

### Performance Comparison

| Criteria | Custom CNN | MobileNetV2 |
|----------|------------|-------------|
| Accuracy | 80-85% | 85-90% |
| Inference Speed | Average | Fast |
| Training Time | Slower | Faster |
| Model Size | 8-10 MB | 14-15 MB |
| Robustness | Good | Excellent |
| Best For | Small datasets | Production |

## Troubleshooting

### Error: ModuleNotFoundError: No module named 'tensorflow'
```bash
pip install -r requirements.txt
```
### Error: Model not found

First train the model
```python
python main.py train
```
### Error: Webcam not accessible

Check webcam is not in use
Windows: Check Device Manager
Linux: ls /dev/video*

### Model serialization error

Remove old models and retrain
```bash
rm -rf models/
python main.py train
```
### TensorBoard for log visualization

tensorboard --logdir logs/
Open http://localhost:6006 in browser

## Performance

### Training Time (estimated)

| Model | CPU (no GPU) | GPU |
|-------|--------------|-----|
| Custom CNN | 5-10 min | 2-5 min |
| MobileNetV2 | 3-5 min | 1-3 min |
| Both | 8-15 min | 3-8 min |

### Inference Time (per image)

| Model | CPU | GPU |
|-------|-----|-----|
| Custom CNN | ~50 ms | ~10 ms |
| MobileNetV2 | ~30 ms | ~5 ms |

## Customization

### Modify Parameters in config/settings.py

# Image dimensions
IMAGE_SIZE = (224, 224)

# Batch size
BATCH_SIZE = 32

# Number of epochs
EPOCHS = 15

# Confidence threshold for unknowns
SEUIL_CONFIANCE_MIN = 70.0

# Classes
CLASS_NAMES = ["motos", "voitures"]

### Add New Classes

1. Modify CLASS_NAMES in config/settings.py
2. Add subfolders in dataset/
3. Change label_mode="binary" to label_mode="categorical"
4. Adjust model output layers

## Dependencies

tensorflow>=2.19.0       # Deep Learning
opencv-python>=4.8.0     # Video processing
matplotlib>=3.7.0        # Visualization
numpy>=1.24.0            # Numerical computation
pandas>=2.0.0            # Data management
Pillow>=10.0.0           # Image processing

## Authors
[RANDRIANAIVO Andrandraina](https://www.linkedin.com/in/andrandraina-randrianaivo/)

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Acknowledgments

- TensorFlow for deep learning tools
- MobileNetV2 for transfer learning
- OpenCV for video processing

## Contact

For questions or suggestions, please contact the authors.
