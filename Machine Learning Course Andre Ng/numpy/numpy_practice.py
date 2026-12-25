import numpy as np

# # x = np.array([1, 2, 3, 4])
# # y = np.array([4, 7, 10, 13])

# # w = 2
# # b = 1


# def compute_cost(x, y, w, b):
#     cost = 0
#     for i in range(len(x)):
#         x_i = x[i]
#         y_i = y[i]
#         y_pred = w * x_i + b
#         cost += (y_i - y_pred) ** 2
#     return (cost) / (2 *len(x))

# # print(compute_cost(x, y, w, b))


# # x = np.array([1, 2, 3, 4])
# # y = np.array([4, 7, 10, 13])

# # w = 2
# # b = 1

# def compute_gradient(x, y, w, b):
#     m = x.shape[0]
#     dj_dw = 0
#     dj_db = 0
#     for i in range(m):
#         x_i = x[i]
#         y_i = y[i]
#         y_pred = w * x_i + b
#         dj_dw += (y_pred - y_i) * x_i
#         dj_db += (y_pred - y_i)
#     dj_dw /= m
#     dj_db /= m
#     return dj_dw, dj_db

# # print(compute_gradient(x, y, w, b))

# x = np.array([1, 2, 3, 4])
# y = np.array([4, 7, 10, 13])

# w = 0
# b = 0
# alpha = 0.1
# iterations = 1000

# def gradient_descent(x, y, w, b, alpha, iterations):
#     cost_history = []
#     m = x.shape[0]
#     for i in range(iterations):
#         dj_dw, dj_db = compute_gradient(x, y, w, b)
#         new_w = w - alpha * dj_dw
#         new_b = b - alpha * dj_db
#         w = new_w
#         b = new_b
#         cost = compute_cost(x, y, w, b)
#         cost_history.append(cost)

#         if i % 100 == 0:
#             print(f"Iteration {i}: Cost = {cost}")
        
#     return w, b, cost_history

# gradient_descent(x, y, w, b, alpha, iterations)

# a = np.zeros(10)
# print(a.shape)
# print(a.ndim)
# print(a.size)
# print(a.dtype)
# print(a[::-1])
# b = np.ones(5)
# print(b.shape)
# print(b.ndim)
# print(b.size)
# print(b.dtype)
# c = np.arange(2,21,2)
# print(c.shape)
# print(c.ndim)
# print(c.size)
# print(c.dtype)
# d = np.random.random(1,10,6)
# print(d.shape)
# print(d.ndim)
# print(d.size)
# print(d.dtype)
# x = np.array([150,4,2,10,3])
# print(c.ndim)
# print(c.size)
# print(c.dtype)
# print(x.shape)
# w = np.zeros(len(x))
# print(d.ndim)
# print(d.size)
# print(d.dtype)


# x = np.array([1, 2, 3, 4])
# y = np.array([4, 7, 10, 13])

# w = 2
# b = 1

# def compute_cost_vectorized(x, y, w, b):
#     y_hat = w * x + b
#     a = np.sum((y - y_hat) ** 2)
#     return a / (2 * len(x))

# print(compute_cost_vectorized(x, y, w, b))

# def compute_gradient_vectorized(x, y, w, b):
#     y_hat = w * x + b
#     error = y_hat - y
#     dj_dw = np.sum(error * x)/len(x)
#     dj_db = np.sum(error)/len(x)
#     return dj_dw, dj_db

# dj_dw, dj_db = compute_gradient_vectorized(x, y, w, b)
# print(dj_dw)
# print(dj_db)


# x = np.array([150, 4, 2, 10])
# w = np.array([2, 15, 10, -3])
# b = 50

# def predict_loop(x, w, b):
#     y_pred = 0
#     for i in range(len(x)):
#         x_i = x[i]
#         w_i = w[i]
#         y_pred += w_i * x_i
#         # print(f"Prediction for x{i}: {y_pred}")
#     return y_pred+b

# def predict_vectorized(x, w, b):
#     # Используй np.sum()
#     y_pred = np.sum(w * x) + b
#     # print(f"Prediction: {y_pred}")
#     return y_pred

# def predict_dot(x, w, b):
#     # Используй np.dot()
#     y_pred = np.dot(w, x) + b
#     # print(f"Prediction: {y_pred}")
#     return y_pred

# print(predict_loop(x, w, b))
# print(predict_vectorized(x, w, b))
# print(predict_dot(x, w, b))


# a = np.arange(1,25)
# b = a.reshape(6,4)
# print(b)
# c = a.reshape(3,8)
# print(c)
# d = a.reshape(-1,12)
# print(d)
# e = a.reshape(-1)
# print(e)

# data = np.array([
#     150, 4, 2, 10,
#     200, 5, 3, 15,
#     100, 2, 1, 5,
#     180, 4, 2, 8
# ])

# X = data.reshape(-1,4)
# print(X)
# m,n = X.shape
# print(m)
# print(n)
# w = np.zeros(n)
# print(w)

# data = np.array([
#     [150, 4, 2, 10, 400],
#     [200, 5, 3, 15, 510],
#     [100, 2, 1, 5, 280],
#     [180, 4, 2, 8, 450],
#     [250, 6, 3, 20, 600]
# ])

# X = data[:,:-1]
# print(X)
# y = data[2,2]
# print(y)
# z = data[2]
# h = data[:,0]
# print(h)
# l = data[:3]
# print(l)
# m = data[:,:-2]
# print(m)
# pp = data.mean(axis=0)
# print(pp)
# maxim = data.max(axis=0)
# print(maxim)
# zeros = np.zeros(X.shape[1])
# print(zeros)

# data = np.array([
#     [150, 4, 2, 10, 400],
#     [200, 5, 3, 15, 510],
#     [100, 2, 1, 5, 280],
#     [180, 4, 2, 8, 450],
#     [250, 6, 3, 20, 600]
# ])

# w = np.array([2, 15, 10, -3])
# b = 50

# def predict(x, w, b):
#     return x@w + b

# print(predict(X, w, b))

# def compute_cost(X, y, w, b):
#     y_hat = X@w + b
#     error = y_hat - y
#     a = np.sum(error ** 2)
#     return a / (2 * len(y))

# print(compute_cost(X, y, w, b))

def jacobian(l1, l2, theta1, theta2):
    theta1 = np.radians(theta1)
    theta2 = np.radians(theta2)
    j11 = -l1 * np.sin(theta1) - l2 * np.sin(theta1 + theta2)
    j12 = -l2 * np.sin(theta1 + theta2)
    j21 = l1 * np.cos(theta1) + l2 * np.cos(theta1 + theta2)
    j22 = l2 * np.cos(theta1 + theta2)
    return np.round(np.array([[j11, j12], [j21, j22]]), 2)  

def end_effector_velocity(J, joint_velocities):
    return J @ joint_velocities

def required_joint_velocities(J, target_velocity):
    return np.round(np.linalg.pinv(J) @ target_velocity, 2) #pingv for every matrix

l1, l2 = 1, 1
theta1, theta2 = 0, 90
J = jacobian(l1, l2, theta1, theta2)
joint_velocities = np.array([0.2, 0.3])
target_velocity = np.array([0.2, 0])

print(J)
print(end_effector_velocity(J, joint_velocities))
print(required_joint_velocities(J, target_velocity))