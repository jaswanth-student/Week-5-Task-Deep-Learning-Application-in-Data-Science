Week 5 – Deep Learning Application in Data Science

CIFAR-10 Image Classification using Convolutional Neural Networks






📌 Project Overview

This project was completed as part of Week 5: Deep Learning Application in Data Science.

The objective was to understand the practical workflow of deep learning by selecting a publicly available dataset, designing neural network models, training them using Python and TensorFlow, evaluating their performance, and critically analyzing the results.

For this project, the CIFAR-10 dataset was selected. A baseline Convolutional Neural Network (CNN) was first developed and evaluated. An improved CNN was then designed with additional architectural components intended to improve feature learning and generalization.

Final Results

Metric

Baseline CNN

Improved CNN

Test Accuracy

69.70%

73.43%

Test Loss

0.9206

0.7956

Precision

0.7009

0.7477

Recall

0.6970

0.7343

F1-score

0.6967

0.7305

Accuracy improvement: 3.73 percentage points.

🎯 Objectives

Understand the fundamentals of deep learning.

Work with a real-world image classification dataset.

Prepare image data for neural network training.

Build a baseline CNN model.

Design an improved CNN architecture.

Train the models using TensorFlow/Keras.

Monitor training and validation accuracy and loss.

Evaluate the models using multiple metrics.

Analyze classification errors using confusion matrices.

Compare baseline and improved models.

Identify challenging CIFAR-10 classes.

Document the complete deep learning workflow.

🧠 Problem Statement

Given a 32 × 32 RGB image, predict which one of the 10 CIFAR-10 classes the image belongs to.

This is a multi-class image classification problem.

CIFAR-10 Classes

ID

Class

0

Airplane

1

Automobile

2

Bird

3

Cat

4

Deer

5

Dog

6

Frog

7

Horse

8

Ship

9

Truck

📊 Dataset

The project uses the CIFAR-10 image dataset.

Property

Value

Training images

50,000

Testing images

10,000

Image size

32 × 32

Channels

3 RGB

Number of classes

10

Training images per class

5,000

Testing images per class

1,000

Input shape

(32, 32, 3)

Training class distribution

Airplane   : 5000
Automobile : 5000
Bird       : 5000
Cat        : 5000
Deer       : 5000
Dog        : 5000
Frog       : 5000
Horse      : 5000
Ship       : 5000
Truck      : 5000

The dataset is balanced, so class imbalance was not a major issue.

🔄 Project Workflow

CIFAR-10 Dataset
       ↓
Data Loading
       ↓
Data Inspection
       ↓
Normalization / Preprocessing
       ↓
Train / Validation / Test Data
       ↓
Baseline CNN
       ↓
Baseline Training
       ↓
Baseline Evaluation
       ↓
Improved CNN
       ↓
Improved Training
       ↓
Improved Evaluation
       ↓
Confusion Matrix
       ↓
Class-wise Metrics
       ↓
Prediction & Confidence Analysis
       ↓
Baseline vs Improved Comparison
       ↓
Final Analysis

🛠️ Technologies Used

Technology

Purpose

Python

Programming language

TensorFlow

Deep learning framework

Keras

Neural network API

NumPy

Numerical operations

Matplotlib

Visualization

Seaborn

Confusion matrix visualization

Scikit-learn

Evaluation metrics

Google Colab

Development environment

📦 Main Libraries

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import layers, models
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

🧹 Data Preprocessing

The image data is prepared before being passed to the neural network.

Pixel values are normalized so that they are represented on a smaller numerical scale.

normalized_pixel = pixel / 255.0

The input image therefore has the shape:

32 × 32 × 3

The labels correspond to the ten CIFAR-10 classes.

🏗️ Baseline CNN

The baseline CNN was created to establish a reference performance.

General architecture

Input Image
    ↓
Convolution
    ↓
Activation
    ↓
Pooling
    ↓
Convolution
    ↓
Pooling
    ↓
Feature Representation
    ↓
Dense Classification Layers
    ↓
10-Class Output

The baseline model achieved:

Test Accuracy : 69.70%
Test Loss     : 0.9206

📈 Baseline Training

The baseline model was trained for 10 epochs.

The recorded final training results were approximately:

Training Accuracy   : 79.58%
Validation Accuracy : 69.57%

The difference between training and validation performance indicates a generalization gap and possible overfitting tendency.

📊 Baseline Evaluation

Metric

Result

Test Accuracy

69.70%

Test Loss

0.9206

Precision

0.7009

Recall

0.6970

F1-score

0.6967

The baseline classification report was:

Class

Precision

Recall

F1-score

Airplane

0.71

0.75

0.73

Automobile

0.83

0.81

0.82

Bird

0.65

0.53

0.58

Cat

0.47

0.58

0.52

Deer

0.66

0.64

0.65

Dog

0.64

0.54

0.58

Frog

0.80

0.76

0.78

Horse

0.75

0.75

0.75

Ship

0.74

0.84

0.79

Truck

0.78

0.77

0.78

🚀 Improved CNN

The improved model was designed to provide stronger feature extraction and better generalization.

The architecture included:

Multiple convolutional layers

Batch normalization

Max pooling

Global average pooling

Dense layers

Dropout

Architecture overview

Input
  ↓
Conv2D
  ↓
Batch Normalization
  ↓
MaxPooling2D
  ↓
Conv2D
  ↓
Batch Normalization
  ↓
MaxPooling2D
  ↓
Conv2D
  ↓
Batch Normalization
  ↓
MaxPooling2D
  ↓
Conv2D
  ↓
Batch Normalization
  ↓
GlobalAveragePooling2D
  ↓
Dense
  ↓
Dropout
  ↓
Dense
  ↓
10 Classes

The exact layer configuration and hyperparameters are available in the project notebook.

🧪 Improved Model Training

The improved CNN was trained for 15 epochs.

Recorded final epoch:

Training Accuracy   : 76.47%
Training Loss       : 0.6950
Validation Accuracy : 74.06%
Validation Loss     : 0.7730

The best recorded validation accuracy during the run was:

76.93%

at epoch 14.

Validation performance fluctuated across epochs, showing that generalization varied during training.

🏆 Improved Model Results

Metric

Improved CNN

Test Accuracy

73.43%

Test Loss

0.7956

Precision

0.7477

Recall

0.7343

F1-score

0.7305

📈 Model Comparison

Metric

Baseline

Improved

Result

Accuracy

69.70%

73.43%

+3.73 pp

Precision

0.7009

0.7477

Improved

Recall

0.6970

0.7343

Improved

F1-score

0.6967

0.7305

Improved

Test Loss

0.9206

0.7956

Reduced

Accuracy Improvement = 73.43 - 69.70
                     = 3.73 percentage points

🔬 Improved Class-wise Performance

Class

Precision

Recall

F1-score

Airplane

0.8607

0.6610

0.7477

Automobile

0.8213

0.9010

0.8593

Bird

0.6667

0.6740

0.6703

Cat

0.6621

0.4820

0.5579

Deer

0.7322

0.7110

0.7215

Dog

0.7660

0.5400

0.6334

Frog

0.5983

0.9310

0.7285

Horse

0.6705

0.8730

0.7585

Ship

0.9179

0.7710

0.8380

Truck

0.7818

0.7990

0.7903

🥇 Best and Worst Classes

Best-performing class

Class     : Automobile
F1-score  : 0.8593
Recall    : 0.9010

Worst-performing class

Class     : Cat
F1-score  : 0.5579
Recall    : 0.4820

Automobile was the strongest class according to F1-score, while Cat was the weakest.

❌ Error Analysis

The most significant reported confusion was:

Actual Class     : Cat
Predicted Class  : Frog
Number of Errors : 176

This indicates that 176 actual cat images were classified as frogs.

The low resolution of CIFAR-10 images makes fine visual distinctions difficult. Animal classes can also have similar colors, textures, backgrounds, and shapes.

🧩 Confusion Matrix

The confusion matrix compares:

Rows: actual labels

Columns: predicted labels

A strong diagonal indicates correct predictions.

Large off-diagonal values indicate frequent classification errors.

The improved model showed strong diagonal performance for several classes, while Cat had comparatively more misclassifications.

🖼️ Prediction Analysis

The project visualized sample predictions, including both correct and incorrect classifications.

Examples included:

Actual: Cat
Predicted: Cat

Actual: Ship
Predicted: Ship

Actual: Airplane
Predicted: Ship

Actual: Frog
Predicted: Frog

Correct predictions were displayed separately from incorrect predictions to make model behavior easier to inspect visually.

🎯 Prediction Confidence

The project also visualized confidence scores for sample predictions.

Examples:

Actual: Truck
Predicted: Truck
Confidence: 98.5%

Actual: Horse
Predicted: Horse
Confidence: 100.0%

Actual: Ship
Predicted: Ship
Confidence: 99.9%

Actual: Airplane
Predicted: Airplane
Confidence: 99.7%

An example of an uncertain incorrect prediction was:

Actual: Deer
Predicted: Bird
Confidence: 48.9%

Confidence analysis helps identify predictions where the model is uncertain.

📌 Correct vs Incorrect Predictions

Final improved model:

Total Test Images       : 10,000
Correct Predictions     : 7,343
Incorrect Predictions   : 2,657
Accuracy                : 73.43%

Therefore:

Correct   = 73.43%
Incorrect = 26.57%

⚠️ Challenges Encountered

1. Low Image Resolution

CIFAR-10 images are only:

32 × 32 × 3

Small visual details can therefore be difficult to learn.

2. Generalization Gap

The baseline model ended with approximately:

Training Accuracy   : 79.58%
Validation Accuracy : 69.57%

This shows a noticeable difference between training and validation performance.

3. Validation Fluctuations

The improved model's validation accuracy and loss changed considerably across epochs.

This demonstrates that training performance and validation performance should both be monitored.

4. Computational Cost

The improved CNN required more computation per epoch than the baseline experiment, making training time a practical consideration.

🛡️ Improvement Techniques

Batch Normalization

Used to stabilize activations during training.

Max Pooling

Used to reduce spatial dimensions while retaining important feature information.

Global Average Pooling

Used to create a compact feature representation before classification.

Dropout

Used as a regularization method to reduce over-dependence on individual neurons.

📊 Critical Analysis

The improved CNN clearly outperformed the baseline in the final test evaluation.

The test accuracy increased from:

69.70% → 73.43%

and test loss decreased from:

0.9206 → 0.7956

Precision, recall, and F1-score also improved.

However, the model still produced:

2,657 incorrect predictions

out of 10,000 test images.

The class-wise results were also uneven. Automobile was highly successful, while Cat remained difficult.

The experiment therefore demonstrates that improving network architecture can produce measurable gains, but image resolution and class ambiguity remain important limitations.

💡 Key Insights

CNNs are effective for image classification.

A baseline model provides an important reference point.

Architectural improvements can increase generalization performance.

Accuracy alone does not fully describe model behavior.

Precision, recall, and F1-score provide additional information.

Confusion matrices reveal specific classification errors.

CIFAR-10's low resolution creates challenging cases.

Automobile was the best class by F1-score.

Cat was the weakest class by F1-score.

Cat → Frog was the most frequently reported confusion.

The improved CNN reduced test loss.

Training and validation curves are important for identifying generalization issues.

📁 Suggested Repository Structure

Week-5-Deep-Learning-CIFAR10/
│
├── Week_5_Deep_Learning_CIFAR10.ipynb
│
├── README.md
│
├── report/
│   └── Week_5_Deep_Learning_CIFAR10_Brief_Report.docx
│
├── screenshots/
│   ├── dataset_distribution.png
│   ├── baseline_training.png
│   ├── baseline_accuracy_loss.png
│   ├── baseline_confusion_matrix.png
│   ├── improved_architecture.png
│   ├── improved_accuracy_loss.png
│   ├── improved_confusion_matrix.png
│   ├── model_comparison.png
│   ├── prediction_samples.png
│   ├── correct_incorrect.png
│   └── confidence_predictions.png
│
└── results/
    └── final_results.txt

Rename the screenshot files to match the actual files in your repository.

▶️ How to Run

Google Colab

Open the notebook in Google Colab.

Select a Python runtime.

Run the cells sequentially.

Allow the CIFAR-10 dataset to download/load.

Execute preprocessing.

Train the baseline CNN.

Evaluate the baseline.

Train the improved CNN.

Evaluate the improved model.

Generate the graphs and confusion matrices.

Local Environment

Install the main dependencies:

pip install tensorflow numpy matplotlib seaborn scikit-learn

Then open the notebook:

jupyter notebook

Run the notebook cells in order.

🧪 Evaluation Metrics

Accuracy

Accuracy =
Correct Predictions / Total Predictions

Final improved accuracy:

73.43%

Precision

Precision =
True Positives / (True Positives + False Positives)

Final weighted precision:

0.7477

Recall

Recall =
True Positives / (True Positives + False Negatives)

Final weighted recall:

0.7343

F1-score

F1 =
2 × Precision × Recall
----------------------
Precision + Recall

Final weighted F1-score:

0.7305

🔮 Future Improvements

Possible future work includes:

More extensive data augmentation

Hyperparameter tuning

Learning-rate scheduling

Early stopping

More systematic regularization

Transfer learning

Larger/deeper CNN architectures

More extensive validation experiments

Testing multiple random seeds

More detailed error analysis

📚 Conclusion

This project demonstrated a complete deep learning workflow for CIFAR-10 image classification.

The baseline CNN achieved:

69.70% test accuracy

The improved CNN achieved:

73.43% test accuracy

giving an improvement of:

3.73 percentage points

The improved model also achieved lower test loss and better overall precision, recall, and F1-score.

The experiment showed the importance of:

CNN architecture design

Data preprocessing

Training and validation monitoring

Multiple evaluation metrics

Confusion-matrix analysis

Class-wise evaluation

Prediction visualization

Critical error analysis

The final analysis identified Automobile as the best-performing class and Cat as the weakest class by F1-score. The most significant reported confusion was Cat → Frog, with 176 errors.

Overall, the project demonstrates how deep learning can be applied to a practical image classification problem and how systematic evaluation can be used to compare and improve models.

📸 Screenshots to Include

The repository should include the experiment screenshots for:

CIFAR-10 class distribution

Baseline training output

Baseline accuracy/loss curves

Baseline confusion matrix

Improved CNN architecture/model summary

Improved accuracy/loss curves

Improved confusion matrix

Baseline vs improved accuracy

Sample correct/incorrect predictions

Correct vs incorrect prediction chart

Confidence-based predictions

Final model comparison

Final experiment results

👨‍💻 Project Information

Field

Details

Project

Week 5 – Deep Learning Application in Data Science

Dataset

CIFAR-10

Task

Multi-class image classification

Framework

TensorFlow / Keras

Environment

Google Colab

Models

Baseline CNN + Improved CNN

Training images

50,000

Testing images

10,000

Classes

10

Baseline accuracy

69.70%

Improved accuracy

73.43%

Improvement

3.73 percentage points

⭐ Final Result

==================================================
              FINAL PROJECT RESULT
==================================================

Dataset               : CIFAR-10
Training Images       : 50,000
Testing Images        : 10,000
Image Size            : 32 × 32 × 3
Number of Classes     : 10

Baseline CNN
Test Accuracy         : 69.70%
Test Loss             : 0.9206

Improved CNN
Test Accuracy         : 73.43%
Test Loss             : 0.7956

Accuracy Improvement  : 3.73 percentage points

Best Class            : Automobile
Best F1-score         : 0.8593

Worst Class           : Cat
Worst F1-score        : 0.5579

Most Confused Pair    : Cat → Frog
Number of Confusions  : 176

Correct Predictions   : 7,343
Incorrect Predictions : 2,657

============================
