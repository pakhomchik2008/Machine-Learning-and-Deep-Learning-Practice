import math

from train import MLP, load_model

def normalize(model,distance,heading_error):
    normalized_dataset = distance/5
    normalized_err = (heading_error)/math.pi
    pred = model([normalized_dataset,normalized_err])
    return pred[0].data, pred[1].data

model = MLP(2,[16,16,2])
load_model(model,'weights.json')
distances = [2, 1, 1, 0]
angles = [0, math.pi/2, -math.pi/2, 0]

for d,err in zip(distances, angles):
    print(normalize(model,d,err))