# Deep Learning with PyTorch

This repository covers fundamental to advanced deep learning concepts using PyTorch, with practical implementations of various neural network architectures and real-world projects.

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Models & Topics](#models--topics)
- [Projects](#projects)
- [Usage](#usage)
- [Requirements](#requirements)
- [Author](#author)
- [Contact & Support](#contact--support)

## Overview

This repository is designed for understanding deep learning concepts and implementing them using PyTorch. It progresses from fundamental tensor operations to advanced architectures like Convolutional Neural Networks (CNNs) and covers optimization techniques, training strategies, and practical applications.

### Key Features

- **Progressive Learning Path**: Structured from basics to advanced topics
- **Hands-on Implementations**: Working code examples for each concept
- **Multiple Projects**: Real-world applications demonstrating practical usage
- **Jupyter Notebooks**: Interactive learning with visualizations
- **Best Practices**: Proper model architecture design and training patterns

## Project Structure

```
DL with PyTorch/
├── models/
│   ├── 1-Tensors/                          # PyTorch Tensor Fundamentals
│   │   ├── 1-PyTorch-1D-Tensors/
│   │   ├── 2-PyTorch-2D-Tensors/
│   │   ├── 3-Differentiation-in-PyTorch/
│   │   └── 4-Dataset/
│   │
│   ├── 2-Linear-Regression/                # Linear Regression Models
│   │   ├── 1-Linear-Regression-1D/
│   │   ├── 2-Linear-Regression-One-Param/
│   │   └── 3-Linear-Regression-Prediction/
│   │
│   ├── 3-Stochastic-Gradient-Descent/      # Optimization Basics
│   │   ├── v1/
│   │   └── v2/
│   │
│   ├── 4-Mini-Batch-Gradient-Descent/      # Mini-Batch Optimization
│   │
│   ├── 5-Optimization/                     # Advanced Optimization Techniques
│   │
│   ├── 6-Training-and-Validation-Data/     # Dataset Management
│   │
│   ├── 7-Multiple-Linear-Regression/       # Advanced Regression
│   │   ├── 1-Training/
│   │   ├── 2-Prediction/
│   │   └── 3-Multiple-output/
│   │
│   ├── 8-Logistic-Regression-For-Classification/  # Classification Basics
│   │   ├── 1-Logistic-Regression-Prediction/
│   │   ├── 2-Logistic-Regression-MSE/
│   │   └── 3-Logistic-Regression-Cross-Entropy/
│   │
│   ├── 9-Softmax-Regression/               # Multi-class Classification
│   │   ├── 1-Softmax-Regression-One-Diamension/
│   │   └── 2-Softmax-Classifier/
│   │
│   ├── 10-Shallow-Neural-Network/          # Shallow Neural Networks
│   │   ├── 1-Hiddle-Neurons/
│   │   ├── 2-Multiple-Dimensional-input/
│   │   ├── 3-Multi-Class-Neural-Network/
│   │   └── 4-Activation-Functions/
│   │
│   ├── 11-Deep-Neural-Network/             # Deep Neural Networks
│   │   ├── 1-Simple-Deep-Neural-Network/
│   │   ├── 2-DNN-With-nn.Module/
│   │   ├── 3-Dropout/
│   │   ├── 4-Neural-Network-Weight-Initialization/
│   │   ├── 5-Gradient-Descent-With-Momentum/
│   │   └── 6-Batch-Normalization/
│   │
│   ├── 12-Convolutional-Neural-Network/    # CNNs
│   │   ├── 1-Convolution/
│   │   ├── 2-Activation-Function-and-Maxpooling/
│   │   ├── 3-Multiple-Output-And-Input-Channels/
│   │   └── 4-CNN/
│   │
│   └── Projects/
│       ├── 1-Neural-Network-for-Breast-Cancer-Classification/
│       ├── 2-League-of-Legends-Match-Predictor/
│       └── 3-CNN-for-Anime-Image-Classification/
│
├── config/                                 # Configuration Files
│   ├── config_loader.py
│   └── config.yaml
│
├── services/                               # Utility Services
│   ├── __init__.py
│   └── translator.py
│
├── utils/                                  # Helper Functions
│   ├── __init__.py
│   └── helpers.py
│
├── tests/                                  # Unit Tests
│   ├── __init__.py
│   └── test_agent.py
│
├── logs/                                   # Training Logs
│
├── sample-notebook/                        # Example Notebooks
│
├── requirements.txt                        # Python Dependencies
├── environment.yml                         # Conda Environment
├── setup.py                                # Package Setup
├── main.py                                 # Main Entry Point
└── README.md                               # This File
```

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- Conda (recommended) or pip for package management

### Using Conda (Recommended)

```bash
# Create environment from environment.yml
conda env create -f environment.yml

# Activate environment
conda activate dl-pytorch
```

### Using pip

```bash
# Install required packages
pip install -r requirements.txt
```

### Verify Installation

```python
import torch
import torch.nn as nn
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
```

## Models & Topics

### 1. **Tensors (Models 1)**
Foundation of PyTorch computations.
- 1D and 2D tensor operations
- Automatic differentiation
- Dataset handling basics

### 2. **Linear Regression (Model 2)**
Understanding linear relationships between variables.
- 1D regression
- Parameter estimation
- Prediction on new data

### 3. **Gradient Descent Variants (Models 3-4)**
Optimization algorithms for training.
- Stochastic Gradient Descent (SGD)
- Mini-Batch Gradient Descent
- Convergence analysis

### 4. **Optimization Techniques (Model 5)**
Advanced optimization strategies.
- Learning rate scheduling
- Momentum optimization
- Adaptive methods (Adam, RMSprop)

### 5. **Data Management (Model 6)**
Proper dataset handling and splitting.
- Training/Validation/Test splits
- DataLoader usage
- Data normalization

### 6. **Multiple Linear Regression (Model 7)**
Multi-variable regression problems.
- Multiple input features
- Multiple output prediction
- Feature scaling

### 7. **Classification Models (Models 8-9)**
Binary and multi-class classification.
- Logistic Regression
- Softmax Regression
- Loss functions (MSE, Cross-Entropy)

### 8. **Shallow Neural Networks (Model 10)**
Introduction to neural networks.
- Hidden layer concepts
- Activation functions
- Multi-class classification with networks

### 9. **Deep Neural Networks (Model 11)**
Advanced neural network architectures.
- Multiple layers (depth)
- nn.Module usage
- Regularization techniques (Dropout)
- Weight initialization strategies
- Batch Normalization
- Momentum-based training

### 10. **Convolutional Neural Networks (Model 12)**
Image processing and computer vision.
- Convolution operations
- Max pooling
- Multi-channel convolutions
- CNN architectures

## Projects

### 1. **Neural Network for Breast Cancer Classification**
**Objective**: Binary classification of breast cancer diagnosis

**Key Features**:
- Real-world medical dataset
- Feature preprocessing and scaling
- Binary classification model
- Model evaluation and performance metrics

**Skills Demonstrated**:
- Data preprocessing
- Neural network design for tabular data
- Binary classification patterns

### 2. **League of Legends Match Predictor**
**Objective**: Predict match outcomes based on game statistics

**Key Features**:
- Real esports data
- Multi-class classification (team outcome prediction)
- Feature engineering
- Model performance analysis

**Skills Demonstrated**:
- Handling complex datasets
- Feature importance analysis
- Production-ready prediction models

### 3. **CNN for Anime Image Classification**
**Objective**: Classify anime character images using CNNs

**Dataset**: Anime character dataset (130 classes, ~9,738 images)
- Source: [AniWho Paper](https://arxiv.org/pdf/2208.11012v3)
- Platform: Danbooru anime images

**Key Features**:
- Image loading and preprocessing
- Custom Dataset class
- CNN architecture design
- Training visualization
- Validation accuracy evaluation

**Key Concepts**:
- Image transforms and augmentation
- Convolutional and pooling layers
- Transfer learning potential
- Model evaluation on image data

**Implemented Exercises**:
1. Activation function variations (ReLU vs Leaky ReLU)
2. Epoch adjustment and overfitting analysis
3. Multi-class character classification

## Usage

### Running Jupyter Notebooks

```bash
# Activate environment
conda activate dl-pytorch

# Start Jupyter
jupyter notebook

# Or use JupyterLab
jupyter lab
```

### Running a Specific Project

#### Anime Image Classification Example

```bash
# Navigate to project directory
cd models/Projects/3-CNN-for-Anime-Image-Classification/

# Open notebook
jupyter notebook CNN-for-Anime-image-classification.ipynb
```

### Running Tests

```bash
python -m pytest tests/
```

## Requirements

### Core Dependencies

- **torch**: PyTorch deep learning framework
- **torchvision**: Computer vision utilities and datasets
- **numpy**: Numerical computing
- **pandas**: Data manipulation
- **matplotlib**: Visualization
- **scikit-learn**: Machine learning utilities
- **pillow**: Image processing

See `requirements.txt` for complete version specifications.

## Author

**Abhishek Singh**  
Email: [abhikusi73@gmail.com](mailto:abhikusi73@gmail.com)

Repository maintainer and primary contributor.