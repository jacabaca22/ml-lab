import os
os.environ["KERAS_BACKEND"] = "torch"
from keras.callbacks import EarlyStopping
import pandas as pd
df = pd.read_csv("diabetes.csv")
print(df.head())
print(df.info())
print(df.describe())
X = df.drop(columns="Outcome")
y = df["Outcome"]
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,random_state=25,test_size=0.2,stratify=y)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train) #skalowanie danych treningowych (chodzi o to zeby
X_test = scaler.transform(X_test) #skalowanie danych
from keras.models import Sequential
from keras.layers import Input,Dropout,Dense,BatchNormalization
from sklearn.model_selection import StratifiedKFold
folds = StratifiedKFold(n_splits=3)

input_size = X_train.shape[1] # liczba cech
class_num = len(set(y_train)) # liczba klas
import numpy as np

def build_model():
    model = Sequential([
        Input(shape=(input_size,)),
        Dense(64, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(class_num, activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

y_train_arr = y_train.to_numpy()
scores = []
for train_idx, val_idx in StratifiedKFold(n_splits=3, shuffle=True, random_state=25).split(X_train, y_train_arr):
    m = build_model()
    m.fit(X_train[train_idx], y_train_arr[train_idx],
          epochs=50, batch_size=32, verbose=0,
          validation_split=0.2,
          callbacks=[EarlyStopping(patience=5, monitor="val_accuracy", restore_best_weights=True)])
    loss, acc = m.evaluate(X_train[val_idx], y_train_arr[val_idx], verbose=0)
    scores.append(acc)

print(scores, np.mean(scores))
final_model = build_model()
final_model.fit(X_train, y_train_arr, epochs=50, batch_size=32, verbose=0,
                validation_split=0.2,
                callbacks=[EarlyStopping(patience=5, monitor="val_accuracy", restore_best_weights=True)])
loss, acc = final_model.evaluate(X_test, y_test.to_numpy(), verbose=0)
print("Accuracy na teście:", acc)
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
import matplotlib.pyplot as plt
y_pred = final_model.predict(X_test).argmax(axis=1)
print(y_pred)
dane = confusion_matrix(y_pred,y_test,labels=[0,1])
print("Classification report:\n",classification_report(y_pred,y_test))
print("Confusion matrix:\n",confusion_matrix(y_test,y_pred))
display = ConfusionMatrixDisplay(confusion_matrix = dane,display_labels=["Zdrowy","Chory"])
display.plot()
plt.show()