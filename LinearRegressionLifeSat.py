import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


data_root = "https://github.com/ageron/data/raw/main/"

lifesat = pd.read_csv(data_root+"lifesat/lifesat.csv")

X = lifesat[["GDP per capita (USD)"]].values
y = lifesat[["Life satisfaction"]].values

lifesat.plot(kind='scatter',grid=True,x="GDP per capita (USD)",y="Life satisfaction")

plt.axis([23_500,62_500,4,9])
plt.tight_layout()

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X,y)
plt.plot()

X_new = [[33442]]
plt.show()
print("Predicting how satisfied are people in Puerto Rico based on their average yearly salary: ",model.predict(X_new))