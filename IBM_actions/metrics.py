
import numpy as np

def MSE(test, predictions):
    n = len(test)
    mse = 0
    for i in range(n):
        mse += (test[i] - predictions[i])**2
    return (1/n * mse)

def MAE(test, predictions):
    n = len(test)
    mae = 0
    for i in range(n):
        mae += abs(test[i] - predictions[i])
    return (1/n * mae)

def R2(test, predictions):
    n = len(test)
    media_y_real = sum(test) / n
    total_squared = 0
    sum_squared_residuals = 0
    for i in range(n):
        total_squared += (test[i] - media_y_real)**2
        sum_squared_residuals += (test[i] - predictions[i])**2
    r2 = 1 - (sum_squared_residuals / total_squared)
    return r2

def CC2(test, predictions):
    n = len(test)
    media_y_real = sum(test) / n
    media_y_predicho = sum(predictions) / len(predictions)

    suma_numerador = 0
    suma_diferencia_y_real = 0
    suma_diferencia_y_predicho = 0

    for i in range(n):
        diferencia_real = test[i] - media_y_real
        diferencia_predicho = predictions[i] - media_y_predicho
        suma_numerador += diferencia_real * diferencia_predicho
        suma_diferencia_y_real += diferencia_real ** 2
        suma_diferencia_y_predicho += diferencia_predicho ** 2

    denominador = (suma_diferencia_y_real * suma_diferencia_y_predicho) ** 0.5
    cc = suma_numerador / denominador
    return cc
