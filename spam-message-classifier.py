import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset/spam.csv", encoding='latin1')

# Select columns
data = data[['v1', 'v2']]
data.columns = ['category', 'text']

# Convert labels
data['category'] = data['category'].map({
    'ham': 0,
    'spam': 1
})

print("Dataset Imported Successfully!\n")

# Input and output
messages = data['text']
labels = data['category']

# TF-IDF vectorization
tfidf = TfidfVectorizer()

X = tfidf.fit_transform(messages)
y = labels

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=10
)

# Logistic Regression model
classifier = LogisticRegression()

classifier.fit(X_train, y_train)

# Predictions
results = classifier.predict(X_test)

# Accuracy
score = accuracy_score(y_test, results)

print("Logistic Regression Accuracy:", round(score * 100, 2), "%")

# Custom testing
test_message = ["Win cash prizes now by clicking this link"]

test_vector = tfidf.transform(test_message)

prediction = classifier.predict(test_vector)

print("\nTest Message:")
print(test_message[0])

if prediction[0] == 1:
    print("Result: Spam")
else:
    print("Result: Ham")