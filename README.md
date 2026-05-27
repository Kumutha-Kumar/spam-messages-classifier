# SMS Spam Detection System Using Logistic Regression

This project is a Machine Learning based SMS spam detection system that classifies messages as Spam or Ham using Natural Language Processing (NLP) techniques.

## Project Overview

The model analyzes SMS text messages and predicts whether the message is spam or legitimate.

The project uses:

- TF-IDF Vectorization
- Logistic Regression Algorithm
- Text Classification Techniques

## Dataset

Dataset used:
SMS Spam Collection Dataset

Dataset Source:
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Machine Learning Techniques

### TF-IDF Vectorization

TF-IDF converts text messages into numerical feature vectors so that machine learning algorithms can process them.

### Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for binary classification problems.

## Project Workflow

1. Load dataset
2. Clean and prepare data
3. Convert labels into numerical values
4. Apply TF-IDF vectorization
5. Split dataset into training and testing data
6. Train Logistic Regression model
7. Evaluate model accuracy
8. Predict custom SMS messages

## Model Accuracy

The model achieves approximately 96% to 97% accuracy on the testing dataset.

## Example Output

```text
Dataset Imported Successfully!

Logistic Regression Accuracy: 96.91 %

Test Message:
Win cash prizes now by clicking this link

Result: Spam
```

## Installation

Install required libraries:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python spam_classifier.py
```

## Folder Structure

```text
sms-spam-detector/
│
├── dataset/
│   └── spam.csv
│
├── spam_classifier.py
├── requirements.txt
└── README.md
```

## Future Improvements

- Add graphical user interface
- Deploy as web application
- Use deep learning models
- Real-time SMS filtering

## Conclusion

This project demonstrates how Machine Learning and NLP techniques can be used to detect spam messages effectively using Logistic Regression and TF-IDF vectorization.