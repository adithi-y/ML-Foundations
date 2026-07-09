import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt



pima = pd.read_csv("diabetes.csv")


# equate x values to all the features and y value to the outcome

feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
target_col = ['Outcome']

pima[feature_cols] = pima[feature_cols].apply(pd.to_numeric, errors='coerce')
pima.fillna(pima.mean(), inplace=True)


x = pima[feature_cols]
y = pima[target_col].values.ravel()

xtrain, xtest, ytrain, ytest = train_test_split(x,y, test_size = 0.25, random_state=16)

logreg = LogisticRegression(random_state=16, max_iter=1000)

logreg.fit(xtrain,ytrain)

ypred = logreg.predict(xtest)
ytrue = ytest

cm = confusion_matrix(ytrue, ypred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0,1])
disp.plot()
recall = recall_score(ytrue, ypred)
print(f"recall: {recall:.2f}")
precision = precision_score(ytrue, ypred)
print(f"precision: {precision:.2f}")