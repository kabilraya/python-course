# y = mx +c -> y = wx + b (w = weight and b = bias) weight determines the contribution of the input on the result and 
#the bias provides the limit -> provides the predicted value
#MAE 
#MSE (Mean Squared Error) = 1/n(sum((y-y_hat)^2))
#RMSE (Root Mean Sqaured Error)
# to update the value of w and b : w = w - alpha*grad_of_w, b = b - alpha*gradient_of_b; alpha = learning rate = 0.0001(predefined)
#gradient can be calculate by the partial derivative of loss function wrt weight function = 2/n (sum(y_i-y_i_hat))*x_i
#same for bias as well when derivative is done wrt to b_i
#epoch(n) -> to run the data on the model n times
#Supervised Learning
# 1. 
import numpy as np
import pandas as pd
class CustomLinearRegression:
    def __init__(self,alpha = 0.0001, epoch=10):
        self.w1 = np.random.random()
        self.w2 = np.random.random()
        self.b = np.random.random()
        self.alpha = alpha
        self.epoch = epoch
    def fit(self,X,y):
        self.num_rec = X.shape[0] #if self.var is done var becomes as attribute of the class or a datamember
        
        for i in range(self.epoch):
            y_hat = self.predict(X)

            loss = self.loss_mse(y,y_hat)

            diff = y - y_hat

            grad_w1 = (2/self.num_rec) * np.sum(diff * X['X2 house age'])
            grad_w2 = (2/self.num_rec) * np.sum(diff * X['X3 distance to the nearest MRT station'])
            grad_b = (2/self.num_rec) * np.sum(diff)
            self.w1 = self.w1 - self.alpha * grad_w1
            self.w2 = self.w2 - self.alpha * grad_w2
            self.b = self.b - self.alpha * grad_b
        # return self
            
    def predict(self, X):
        return self.w1 * X['X2 house age'] +self.w1 * X['X3 distance to the nearest MRT station'] + self.b
    def loss_mse(self,y,y_hat):
        return np.sum((y - y_hat) ** 2) / self.num_rec

class CustomLinearRegression2:
    def __init__(self,alpha = 0.0001, epoch=15):
        # self.w = None
        self.b = np.random.random()
        self.alpha = alpha
        self.epoch = epoch
    def fit(self,X: pd.DataFrame | pd.Series | np.ndarray,y : pd.Series | np.ndarray):
        self.num_rec, self.num_features = X.shape #(331,5)
        if isinstance(X,pd.DataFrame | pd.Series) and isinstance(y,pd.Series): #if self.var is done var becomes as attribute of the class or a datamember
            X = X.to_numpy()
            y = y.to_numpy()
        elif isinstance(X,np.ndarray) and isinstance(y,np.ndarray):
            pass
        else:
            raise Exception('X should be either pandas dataframe or numpy array')

        self.w = np.random.random(self.num_features)
        print(f"{self.w.shape}")
        for i in range(self.epoch):
            y_hat = self.predict(X)

            loss = self.loss_mse(y,y_hat)

            diff = y - y_hat

            grad_w = (2/self.num_rec) * np.dot(diff, X)
            self.w = self.w - self.alpha * grad_w 

            # grad_w = (2/self.num_rec) * np.sum(diff * X)
            grad_b = (2/self.num_rec) * np.sum(diff)

            # self.w = self.w - self.alpha * grad_w
            self.b = self.b - self.alpha * grad_b
            print(f"{self.w.shape}")
        # return self
            
    def predict(self, X):
        if isinstance(X,pd.DataFrame | pd.Series):
            X = X.to_numpy()

        print(X.shape, self.w.shape)
        return (
            np.dot(X, self.w)+self.b
            )
    def loss_mse(self,y,y_hat):
        return np.mean((y - y_hat) ** 2) / self.num_rec