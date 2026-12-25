def predict(x,w,b):
    return w*x+b


def mean_squared_error(actual,predicted):
    new_l = []
    for act,pred in zip(actual,predicted):
        squared_error = (act - pred)**2
        new_l.append(squared_error)
    return (sum(new_l)/len(new_l))


def compare_models(x,y,models):  
    lowest_mse = []
    for model in models:
        y_hat = []
        w = model['w']
        b = model['b']
        for item in x:
            prediction = predict(item,w,b)
            y_hat.append(prediction)
        lowest_mse.append((model,mean_squared_error(y,y_hat)))
    return min(lowest_mse,key=lambda model:model[1])
    


def compute_cost(x, y, w, b):
    error_list = []
    sum1 = 0
    for i in range(len(x)):
        value = predict(x[i],w,b)
        error_list.append(value-y[i])
    for x in error_list:
        sum1+=x**2
        total = (sum1) / (2*len(error_list))
    return total

import math
def compute_gradient(x, y, w, b):
    error_list = []
    x_err = []
    sum1 = 0

    for xi,yi in zip(x,y):
        value = predict(xi,w,b)
        error = value-yi
        error_list.append(error)
        x_err.append(xi*error)
    error_list_total = sum(error_list)
    x_err_total = sum(x_err)

    dj_dw = (x_err_total) / len(x_err)
    dj_db = (error_list_total) / (len(error_list))
    return(dj_dw,dj_db)

def train(x, y, w, b, learning_rate, iterations):
    for i in range(iterations):
        dw,db = compute_gradient(x,y,w,b)
        new_w = w- learning_rate*(dw)
        new_b = b-learning_rate*(db)
        w = new_w
        b = new_b
        cost = compute_cost(x,y,w,b)
        if i % 100 == 0:
            print(f"Iteration {i + 1}: Cost = {cost:.6f}")
    return w,b


def compare_learning_rates(x, y, learning_rates, iterations):
    result = []
    for lr in learning_rates:   
        # w = 0
        # b = 0
        w, b = train(x,y,0,0,lr,iterations)
        cost = compute_cost(x,y,w,b)
        values = {
        "learning_rate": lr,
        "final_weight": w,
        "final_bias": b,
        "final_cost": cost
        }
        result.append(values)
    return result

def find_best_learning_rate(results):
    return min(results, key=lambda results: results['final_cost'])


x = [1, 2, 3]
y = [3, 5, 7]

learning_rates = [0.001, 0.01, 0.1, 0.3, 0.5]
iterations = 100

results = compare_learning_rates(x, y, learning_rates, iterations)

for result in results:
    print(result)

best = find_best_learning_rate(results)
print("Best model:", best)

    



    


