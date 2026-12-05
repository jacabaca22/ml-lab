import os
os.environ["KERAS_BACKEND"] = "torch"

from keras.models import Sequential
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
input_size = X_train.shape[1] # liczba cech
class_num = len(set(y_train)) # liczba klas
model = Sequential([ #jak dziala model sekwencyjny?
    Input(shape=(input_size,)),
    Dense(64,activation="relu"), # czym jest funkcja aktywacji relu?
    BatchNormalization(),
    Dropout(0.3), # dropout to dezaktywacja 30% neuronow w warstwie ale po co?
    Dense(32,activation="relu"),
    Dense(16,activation="relu"), #Jak dziala
    Dense(class_num,activation="softmax")
])
model.compile( # what does it exactly mean/
    optimizer="Adam",
     loss = "sparse_categorical_crossentropy",
    metrics=["accuracy"] #Dlaczego accuracy i czym dokladnie jest accuracy?
)
from keras.callbacks import EarlyStopping
early_stopping = EarlyStopping(
    patience = 5 ,
    monitor="val_accuracy", #Dlaczego akurat to monitorujemy?
    restore_best_weights = True #Co to znaczy?
)
history = model.fit(
    X_train,y_train,
    epochs = 50,
    validation_split = 0.2, #Przeciez juz dzeililismy na treningowe i testowe to po co robimy to kolejny raz?
    batch_size = 32, #Czym tak naprawde jest batch_size?
    verbose = 1, # Czym jest verbose?
    callbacks=[early_stopping]
)
from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test).argmax(axis=1)
print(accuracy_score(y_test,y_pred))
#malo epochow, warto by bylo dodac wiecej by sprawdzic czy model jest niedotrenowany, accuracy rosnie , model dziala prawidlowo
#(Bardzo mozliwe ze model w okolo 75 procentach jest trafny dlatego, ze niektore wartosci w tabelach sa rowne 0 - np insulin
# Skin thickness,blood pressure (czy powinienem cos zrobic z tymi wartosciami zeby model dzialal lepiej?)