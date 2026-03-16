import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix ,ConfusionMatrixDisplay
data = pd.read_csv(r"C:\Users\ABDERRAHIM\Desktop\4th yr iria\01_S&\AI\pw1\glass.csv")

X = data.iloc[: , 1:10]
Y = data.iloc[: , 10]

model = LogisticRegression()

X_train , X_test , ytrain , ytest = train_test_split(X,Y,test_size=0.2 , random_state=42)
model.fit(X_train,ytrain) 
predictions = model.predict(X_test)
print ( "acc : ",accuracy_score(ytest,predictions))
A = confusion_matrix(ytest,predictions)
print ( "confusion matrix : ",A)

diplay = ConfusionMatrixDisplay ( confusion_matrix=A)
diplay.plot()
plt.show()
newsample =  [[1.51711,14.23,0,2.10,73.78,0,8.75,1.6,00]]
prediction = model.predict(newsample)
print("new predictions : " , prediction)
