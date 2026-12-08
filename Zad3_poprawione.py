import pandas as pd
import numpy as np
df = pd.read_csv("water_potability.csv")
df = df.replace([np.inf,-np.inf],np.nan)
df["ph"] = df["ph"].dropna()
df = df.dropna(subset=["ph","Sulfate","Trihalomethanes"])
print(df.iloc[5,:])
y = df.iloc[:,-1]
X = df.iloc[:,:-1]
X = pd.get_dummies(X) # Warto uzyc jezeli chcemy zmienic wartosci typu string na dane, w naszym przypadku nic nie zmieni
print(X)
print(y)
print(X.shape)
print(y.shape)

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,stratify=y,random_state=103476)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled,y_train)

y_pred = knn.predict(X_test_scaled)

from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

print("Accuracy: ",accuracy_score(y_test,y_pred))
print("Precyzja: ",precision_score(y_test,y_pred))
print("Czułość: ",recall_score(y_test,y_pred))
print("F1: ",f1_score(y_test,y_pred))
print("Macierz pomylek: ",confusion_matrix(y_test,y_pred))
print("")
print(y_pred[0:10])
import matplotlib.pyplot as plt
dane = confusion_matrix(y_test,y_pred)
fig ,ax = plt.subplots(figsize=(6,5))
im = ax.imshow(dane,cmap="viridis")
fig.colorbar(im,ax=ax)
ax.set_title("Macierz pomylek")
for i in range(dane.shape[0]):        # i = wiersz (prawdziwa klasa)
    for j in range(dane.shape[1]):    # j = kolumna (przewidziana klasa)
        ax.text(j, i, dane[i, j], ha="center", va="center", color="white", fontsize=14)

plt.show()
