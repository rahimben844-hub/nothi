import pandas as pd 
import numpy as np 
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score 
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

Data = pd.read_csv(r"C:\Users\ABDERRAHIM\Desktop\4th yr iria\01_S&\AI\pw1\Admission_Predict.csv")
Data["admit"]=(Data["Chance of Admit"]>=0.7).astype(int)

x = Data.drop(columns=["Chance of Admit","admit","Serial No."])
y = Data["admit"]
X_train , X_test , y_train , y_test = train_test_split(x,y,test_size=0.2,random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model=LogisticRegression(max_iter=1000)

model.fit(X_train_scaled,y_train)       
y_pred = model.predict(X_test_scaled)
print("accuracy score : ",accuracy_score(y_test,y_pred))
student = np.array([[337,118,4,4.5,4.5,6.65,0]]) 

S_scaled =scaler.transform(student)
pred = model.predict(S_scaled)
proba = model.predict_proba(S_scaled)
print(f"Probability of Admission: {proba[0][1]}")

