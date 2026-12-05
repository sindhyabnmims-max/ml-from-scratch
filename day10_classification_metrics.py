"""Given actual and predicted values - produce metrics from scratch"""
def classification_metrics(y_true, y_pred):
    '''
    Function returns a dictionary with classification metrics alongsie confusion matrix values
    '''
    if len(y_true) == 0 or len(y_pred) == 0 or len(y_true) != len(y_pred):
        raise ValueError('Input list invalid')
    if any(i not in [0,1] for i in y_pred) or any(i not in [0,1] for i in y_true):
        raise ValueError('Incorrect labels received')
    tp = tn = fp = fn = 0
    for true_val, pred_val in zip(y_true, y_pred):
        if true_val == 1 and pred_val == 1:
            tp += 1
        elif true_val == 1 and pred_val == 0:
            fn += 1
        elif true_val == 0 and pred_val == 1:
            fp += 1
        elif true_val == 0 and pred_val == 0:
            tn += 1
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    if tp == 0 and fp == 0:
        precision = 0.0
    else:
        precision = tp / (tp + fp)
    if tp == 0 and fn == 0:
        recall = 0.0
    else:
        recall = tp / (tp + fn)
    if precision == 0 and recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)    
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# Test A: Perfect predictions
Y_T = [1, 0, 1, 0]
Y_P = [1, 0, 1, 0]
print (classification_metrics(Y_T, Y_P))

# Test B: Everything predicted negative
Y_T = [1, 1, 0, 0]
Y_P = [0, 0, 0, 0]
print (classification_metrics(Y_T, Y_P))

# Test C: No actual positive examples
Y_T = [0, 0, 0, 0]
Y_P = [0, 0, 0, 0]
print (classification_metrics(Y_T, Y_P))