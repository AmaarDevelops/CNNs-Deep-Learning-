import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix
from tensorflow.keras.models import Sequential # Sequential lets you build the neural net layers
from tensorflow.keras.layers import Dense # It's the final output layer / prediction of the neural net
from tensorflow.keras.layers import Conv2D # Extracts features form the input image
from tensorflow.keras.layers import Flatten # Flatten reshapes the image
from tensorflow.keras.layers import MaxPooling2D # MaxPooling2D reduces size of the image
from tensorflow.keras.layers import Dropout # Prevents Overfitting
from tensorflow.keras.utils import to_categorical # converts numeric class into one hot encoded for classification

df = pd.read_csv('mnist_train.csv',encoding='latin1')
df_test = pd.read_csv('mnist_test.csv',encoding='latin1')

null_values = df.isnull().sum()
info = df.info()

print('Null Values :- ', null_values)
print("Info :-", info)
print(df.head())


#Preprocessing

x_train = df.drop("label",axis=1).values
y_train = df['label']
x_test = df_test.drop('label',axis=1).values
y_test = df_test['label']

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

x_train_img = x_train.reshape(-1,28,28)
x_test_img = x_test.reshape(-1,28,28)

y_train_cat = to_categorical(y_train,10)
y_test_cat = to_categorical(y_test,10)

#Perceptron

perceptron = Sequential([
    Flatten(input_shape=(28,28)),
    Dense(10,activation='softmax')
])

perceptron.compile(optimizer = 'sgd',loss='categorical_crossentropy',metrics=['accuracy'])

history_percp = perceptron.fit(x_train_img,y_train_cat,epochs=5,
                               batch_size = 32, validation_data = (x_test_img,y_test_cat),verbose=1)

accuracy_perceptron = perceptron.evaluate(x_test_img,y_test_cat,verbose=0)[1]

print('Accuracy of perceptron :-', accuracy_perceptron)

#ANN
ANN = Sequential([
    Flatten(input_shape=(28,28)),
    Dense(128,activation='relu'),
    Dense(64,activation='relu'),
    Dense(10,activation='softmax')
])

ANN.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

history_ANN = ANN.fit(x_train_img,y_train_cat,epochs=5,
                      batch_size = 32, validation_data=(x_test_img,y_test_cat),verbose=1)

accuracy_ANN = ANN.evaluate(x_test_img,y_test_cat,verbose=0)[1]

print('Accuracy of ANN :-', accuracy_ANN)


#CNN

x_train_cnn = x_train.reshape(-1,28,28,1)
x_test_cnn = x_test.reshape(-1,28,28,1)

CNN = Sequential([
    Conv2D(32,kernel_size=(3,3),activation='relu',input_shape=(28,28,1)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64,kernel_size=(3,3),activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128,activation='relu'),
    Dropout(0.5),
    Dense(10,activation='softmax')
])

CNN.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

history_CNN = CNN.fit(x_train_cnn,y_train_cat,epochs=5,batch_size=32,validation_data=(x_test_cnn,y_test_cat),verbose=1)

accuracy_CNN = CNN.evaluate(x_test_cnn,y_test_cat,verbose=0)[1]

print('Accuracy of CNN :-', accuracy_CNN)
