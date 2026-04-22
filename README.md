# Iris Dataset KNN Classification

## Project Overview
This project demonstrates the implementation of the K-Nearest Neighbors (KNN) machine learning algorithm for a classification task. The model is trained to classify the species of Iris flowers based on their physical measurements. The script calculates and outputs standard machine learning evaluation metrics, including Accuracy, Precision, and Recall.

## Dataset
The dataset used in this project is the well-known **Iris Dataset** (`Iris.csv`).

### Features
The dataset contains four continuous numerical features measured in centimeters:
1. **SepalLengthCm**: Length of the sepal
2. **SepalWidthCm**: Width of the sepal
3. **PetalLengthCm**: Length of the petal
4. **PetalWidthCm**: Width of the petal

### Target Variable
The target variable is the **Species** of the Iris flower. There are three possible classes:
- `Iris-setosa`
- `Iris-versicolor`
- `Iris-virginica`

*Note: The dataset also includes an `Id` column, which is dropped during preprocessing as it is not relevant for predictions.*

## Requirements
To run the script, ensure you have Python installed along with the following libraries:
- `pandas`
- `scikit-learn`

You can install the dependencies using pip:
```bash
pip install pandas scikit-learn
```

## How to Run
Execute the python script from your terminal or command prompt:
```bash
python knn_classification.py
```

## Evaluation Results
The script tests the K-Nearest Neighbors model with various numbers of neighbors (`n_neighbors`). The performance metrics evaluated are **Accuracy**, **Precision**, and **Recall**. 

The results achieved on the testing set (20% of the dataset) are as follows:

| `n_neighbors` | Accuracy | Precision | Recall |
|---------------|----------|-----------|--------|
| 3             | 1.0000   | 1.0000    | 1.0000 |
| 5             | 1.0000   | 1.0000    | 1.0000 |
| 7             | 1.0000   | 1.0000    | 1.0000 |
| 9             | 1.0000   | 1.0000    | 1.0000 |

*Note: Since the Iris dataset is relatively simple, the model achieves a perfect score across these configurations with the current split.*
