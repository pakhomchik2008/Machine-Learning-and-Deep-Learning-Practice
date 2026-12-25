import random
import math

from numpy import real

class Value:
    def __init__(self, data, _children=(), _op='',label=''):
        self.data = data
        self.grad = 0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None
        self.label = label
    def __repr__(self):
        return f"Value(data = {self.data})"
    
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
    
    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        out = Value(t,(self,), 'tanh')

        def _backward():
            self.grad += (1- t**2) * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other
    
    def exp(self):
        x = self.data
        out = Value(math.exp(x),(self,), 'exp')
        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out
    
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other,(self,), f'**{other}')
        def _backward():
            self.grad += other * (self.data**(other-1)) * out.grad
        out._backward = _backward
        return out
    
    def __truediv__(self, other):
        return self * (other**-1)
    
    def __neg__(self):
        return self * -1
    def __sub__(self, other):
        return self + (-other)
    
    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
        


class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        # w * x + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        out = act.tanh()
        return out
    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    def parameters(self):
        params = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params

        
class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

def compute_loss(y_pred,y_true):
    loss = sum(((yp - yt)**2 for yp, yt in zip(y_pred, y_true)), Value(0.0))
    return loss

def update_parametres(model,l_r):
    for p in model.parameters():
        p_new = p - l_r * p.grad
        p.data = p_new.data
from dataset import generate_dataset, normalize_dataset

def train_model(model,xs,ys,epochs,learning_rate):
    for epoch in range(epochs):
        y_pred = [model(x) for x in xs]
        loss = sum((compute_loss(yp, yt) for yp, yt in zip(y_pred, ys)),Value(0.0))
        average_loss = loss / len(xs)
        for p in model.parameters():
            p.grad = 0.0
        average_loss.backward()
        update_parametres(model,learning_rate)
        # print(f'epoch {epoch} average loss {average_loss.data}')


def evaluate_model(model,xs_test,ys_test):
    prediction = [model(x) for x in xs_test]
    loss = sum((compute_loss(yp,yt) for yp,yt in zip(prediction,ys_test)), Value(0.0))
    average_loss = loss/len(ys_test)
    return real(average_loss.data)


import json

def save_model(model,filename):
    parameters = [p.data for p in model.parameters()]
    with open(filename,'w') as f:
        json.dump(parameters,f)

def load_model(model,filename):
    with open(filename,'r') as f:
        loaded_model_json = json.load(f)
    parameters = model.parameters()
    if len(loaded_model_json) == len(parameters):
        for p,saved_value in zip(parameters,loaded_model_json):
            p.data = saved_value
    else:
        raise ValueError("Parameter count mismatch")


random.seed(42)

# Training dataset
xs, ys = generate_dataset(100)
xs = normalize_dataset(xs)

# Training
model = MLP(2, [16, 16, 2])
train_model(model, xs, ys, 100, 0.05)

# Test dataset
xs_test, ys_test = generate_dataset(20)
xs_test = normalize_dataset(xs_test)

# Save trained model
save_model(model, "weights.json")

# Restore trained parameters
new_model = MLP(2, [16, 16, 2])
load_model(new_model, "weights.json")

# Evaluation
original_loss = evaluate_model(model, xs_test, ys_test)
loaded_loss = evaluate_model(new_model, xs_test, ys_test)

print("Original model:", original_loss)
print("Loaded model:", loaded_loss)

assert abs(original_loss - loaded_loss) < 1e-10

print("Model serialization successful!")