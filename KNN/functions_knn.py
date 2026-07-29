
import numpy as np
from scipy.stats import mode
from scipy import stats

def IQR(df, cols):
    
    for col in cols:
        Q1 = df[col].quantile(0.25)  # Primer cuartil
        Q3 = df[col].quantile(0.75)  # Tercer cuartil
        IQR = Q3 - Q1                # Rango intercuartílico

        # Límite inferior y superior para detectar outliers
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Reemplazar los outliers con los límites más cercanos
        df[col] = df[col].apply(lambda x: lower_bound if x < lower_bound else upper_bound if x > upper_bound else x)

    return df

    return outliers

def euclidean(v1, v2):
    return np.sqrt(np.sum((v1 - v2)**2))

def manhattan(v1, v2):
    return sum(np.abs(v1 - v2))

def minkowski(v1, v2, p = 2):
    return np.sum(np.abs(v1 - v2)**p)**(1/p)

def hamming(v1, v2):
    return np.sum(el1 != el2 for el1, el2 in zip(self.vectorA, self.vectorB))

class KNN:
    def __init__(self, k = 5, metric = 'euclidean', p = 2):
        self.k = k
        self.metric = metric
        self.p = p
        
    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X_test):
        preds = []
        
        for test_row in X_test:
            nearest_neighbours = self.get_neighbours(test_row)
            majority = stats.mode(nearest_neighbours)[0][0]
            preds.append(majority)
        return np.array(preds)

    def get_neighbours(self, test_row):
            distances = []
            
            # Calculate distance to all points in X_train
            for (train_row, train_class) in zip(self.X_train, self.y_train):
                if self.metric == 'euclidean':
                    dist = euclidean(train_row, test_row)
                elif self.metric == 'manhattan':
                    dist = manhattan(train_row, test_row)
                elif self.metric == 'minkowski':
                    dist = minkowski(train_row, test_row, self.p)
                elif self.metric == 'hamming':
                    dist = hamming(train_row, test_row)
                else:
                    raise NameError('Supported metrics are Euclidean, Manhattan and Minkowski')
                distances.append((dist, train_class))
                
            distances.sort(key = lambda x: x[0])
            
            neighbours = []
            for i in range(self.k):
                neighbours.append(distances[i][1])
                
            return neighbours
    
    def evaluate(self, preds, y_test):
        #accuracy = sum(preds == y_test) / len(y_test)
        y_mean = y_test.mean()
        ssr = sum((preds - y_mean)**2)
        sst = sum((y_test - y_mean)**2)
        r_squared = ssr / sst 
        return r_squared

def Kfold(data, k):
    fold_size = len(data) // k
    indices = np.arange(len(data))
    folds = []
    
    for i in range(k):
        test_indices = indices[i * fold_size: (i + 1) * fold_size]
        train_indices = np.concatenate([indices[:i * fold_size], indices[(i + 1) * fold_size:]])
        folds.append((train_indices, test_indices))
    return folds
