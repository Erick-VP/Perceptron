import pandas as pd
import random

data = pd.read_csv('training_data.txt', sep=r"\s+")

inputs = data[['x1', 'x2', 'x3']].values
expected_output = data['d'].values

w1 = random.uniform(0, 1)
w2 = random.uniform(0, 1)
w3 = random.uniform(0, 1)
b = random.uniform(0, 1)

Epochs = 1000
LR = 0.01

print("\nStarter weights and bias:")
print(f"w1: {w1}\nw2: {w2}\nw3: {w3}\nb: {b}\n")

def heaviside(u):
    if u >= 0:
        return 1
    else:
        return -1

for epoch in range(Epochs):

    erro = 0

    for j in range(len(inputs)):
        x1, x2, x3 = inputs[j]
        d = expected_output[j]

        # calculate output
        u = w1 * x1 + w2 * x2 + w3 * x3 + b
        # activation function
        y = heaviside(u)

        # calculate error
        e = d - y
        if e != 0:
            erro += 1

        # updating weights and bias
        w1 += LR * e * x1
        w2 += LR * e * x2
        w3 += LR * e * x3
        b += LR * e

    if erro == 0:
        print(f"Training completed in epoch {epoch + 1}")
        break

print("Ending weights and bias:")
print(f"w1: {w1}\nw2: {w2}\nw3: {w3}\nb: {b}")
print("Epochs:", epoch)