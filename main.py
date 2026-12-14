import pandas as pd
from tensorflow import keras
import numpy as np


def normal(x, mi):
    sigma_kw = 5.0
    return np.exp((-(x-mi)**2)/(2*sigma_kw))


def number_to_normal_table(number):
    return [round(normal(x, number-1),4) for x in range(49)]


def number_to_bollean_table(number):
    tab = [0 for _ in range(49)]
    tab[int(number) - 1] = 1
    return tab


data = pd.read_csv("data.txt")
data = pd.DataFrame(data)
data.columns = ['n1', 'n2', 'n3', 'n4', 'n5', 'n6']
data = data.astype(float)
data_range = 30
end = int(0.8 * data.shape[0])

model = keras.Sequential([
    keras.layers.Input(shape=(8820,)),
    keras.layers.Dense(294*100, activation="relu"),
    keras.layers.Dense(294*10, activation="relu"),
    keras.layers.Dense(294, activation="softmax")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

"""
train_data = []
train_labels = []
test_data = []
test_labels = []

# creating training data
for i in range(end):
    row = []
    for j in range(data_range):
        row.extend(number_to_normal_table(data['n1'][i + j]))
        row.extend(number_to_normal_table(data['n2'][i + j]))
        row.extend(number_to_normal_table(data['n3'][i + j]))
        row.extend(number_to_normal_table(data['n4'][i + j]))
        row.extend(number_to_normal_table(data['n5'][i + j]))
        row.extend(number_to_normal_table(data['n6'][i + j]))
    train_data.append(row)

    label = []
    label.extend(number_to_bollean_table(data['n1'][i + data_range]))
    label.extend(number_to_bollean_table(data['n2'][i + data_range]))
    label.extend(number_to_bollean_table(data['n3'][i + data_range]))
    label.extend(number_to_bollean_table(data['n4'][i + data_range]))
    label.extend(number_to_bollean_table(data['n5'][i + data_range]))
    label.extend(number_to_bollean_table(data['n6'][i + data_range]))

    train_labels.append(label)

# creating test data
for i in range(end, data.shape[0] - data_range):
    row = []
    for j in range(data_range):
        row.extend(number_to_normal_table(data['n1'][i + j]))
        row.extend(number_to_normal_table(data['n2'][i + j]))
        row.extend(number_to_normal_table(data['n3'][i + j]))
        row.extend(number_to_normal_table(data['n4'][i + j]))
        row.extend(number_to_normal_table(data['n5'][i + j]))
        row.extend(number_to_normal_table(data['n6'][i + j]))
    test_data.append(row)

    label = []
    label.extend(number_to_bollean_table(data['n1'][i + data_range]))
    label.extend(number_to_bollean_table(data['n2'][i + data_range]))
    label.extend(number_to_bollean_table(data['n3'][i + data_range]))
    label.extend(number_to_bollean_table(data['n4'][i + data_range]))
    label.extend(number_to_bollean_table(data['n5'][i + data_range]))
    label.extend(number_to_bollean_table(data['n6'][i + data_range]))

    test_labels.append(label)

np.save('train_labels', train_labels)
np.save('train_data', train_data)
np.save('test_labels', test_labels)
np.save('test_data', test_data)
"""

test_labels = np.load('test_labels.npy')
train_labels = np.load('train_labels.npy')
test_data = np.load('test_data.npy')
train_data = np.load('train_data.npy')

print(train_data.shape, test_data.shape)
print(train_labels.shape, test_labels.shape)

print("starting training model")
model.fit(train_data, train_labels, epochs=20)

test_loss, test_acc = model.evaluate(test_data, test_labels)
print("Tested loss: ", test_loss)
print("Tested acc: ", test_acc)
print(test_data[-1], len(test_data[-1]))

pred_data = np.array([test_data[-2]])
predicted = model.predict(pred_data)
print("predicted: ")
predicted = np.reshape(predicted, (6, 49))

j = 0
for row in predicted:
    print("number ", j+1)
    j += 1
    for i in range(49):
        if row[i] > max(row)/2:
            print(i + 1, end=' ')
    print("max: ", np.argmax(row)+1)


