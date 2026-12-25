import math
import statistics as st

def meanN(values):
    return st.mean(values)

def num_variance(values):
    return st.pvariance(values)

def standard_deviation(values):
    return st.pstdev(values)

def generalisation_gap(train_loss, test_loss):
    return test_loss-train_loss

print(meanN([80, 90, 100, 90, 90]))
# 90.0

print(num_variance([80, 90, 100, 90, 90]))
# 40.0

print(standard_deviation([80, 90, 100, 90, 90]))
# 6.324555...

print(generalisation_gap(2, 18))
# 16

