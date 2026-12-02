"""Logistic Regression Implementation from Scratch"""
from math import exp 

def sigmoid(z):
    '''
    Calculates sigmoid function
    '''
    return 1/(1 + (exp(-1 * z)))

def train_logistic_regression(x, y, learning_rate, epochs):
    '''
    Gradient Descent Implementation - Binary Cross Entropy
    '''
    if len(x) == 0 or len(y) == 0 or len(x) != len(y) \
    or not isinstance(learning_rate, (int, float)) \
    or not isinstance(epochs, int) or epochs <= 0 \
    or learning_rate <= 0:
        return None
    num_var = len(x[0])
    if num_var == 0 or any(len(i) != num_var for i in x):
        return None
    # Implementation
    weights = [0.0] * num_var
    bias = 0.0
    while epochs > 0:
        p = [0.0] * len(x)
        grad_w = [0.0] * num_var
        grad_b = 0.0
        for i, x_val in enumerate(x):
            z = 0.0
            for j in range(num_var):
                z += x[i][j] * weights[j]
            z = z + bias
            p[i] = sigmoid(z)
        # Gradient for Weights
        for n_var in range(num_var):            
            for i, x_val in enumerate(x):
                grad_w[n_var] += (p[i] - y[i]) * x_val[n_var]
        grad_w = [i/len(x) for i in grad_w]
        grad_b = sum([p[i] - y[i] for i in range(len(y))])
        grad_b = grad_b/len(x)
        # Calculate Weights, Bias
        for i in range(num_var):
            weights[i] -= learning_rate * grad_w[i]
        bias -= learning_rate * grad_b
        epochs -= 1
    return weights, bias

X = [
    [1, 0],
    [2, 0],
    [3, 1],
    [4, 0],
    [5, 1],
    [6, 1],
    [7, 0],
    [8, 1]
]
Y = [0, 0, 0, 0, 1, 1, 1, 1]
LR = 0.1
EPOCHS = 3000
print (sigmoid(-2))
print (sigmoid(0))
print (sigmoid(2))
print (train_logistic_regression(X,Y,LR,EPOCHS))