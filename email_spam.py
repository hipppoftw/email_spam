from pyexpat import features


import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

#Docs - https://www.kaggle.com/code/kratipandya/spam-email-classification/input - https://dev.to/oluwadamisisamuel1/how-to-build-a-logistic-regression-model-a-spam-filter-tutorial-261b
#load the data from CSV File from Kaggle
data = pd.read_csv("spam.csv")

#Split data into training and testing sets so you see how well is your model performing on unseen data
#20% test
x_train, x_test, y_train, y_test = train_test_split(data["Message"], data["Category"], test_size=0.2, random_state=42)


#convert text to numbers because algorithms expect numerical feature vectors as input
vectorizer = TfidfVectorizer()

x_train_features = vectorizer.fit_transform(x_train)
x_test_features = vectorizer.transform(x_test)
"""
fit() - learns the vocabulary: finds all unique words
      - it calculates IDF(numerical statistic that reflects how important a term is within a collection of documents)
transform() - after learning, it converts x_train emails into numerical TF-IDF vectors
"""
#Create regression model
model = LogisticRegression()

model.fit(x_train_features,y_train)

y_pred = model.predict(x_test_features)

accuracy = accuracy_score(y_test,y_pred)
print("Accuracy:", accuracy)
