import numpy as np

class LayerClass:
    def __init__(self, weights, bias):
        self.weights = np.array(weights, dtype=float)
        self.bias = np.array(bias, dtype=float)
    def forward(self, inputs):
        inputs = np.array(inputs)
        output = np.dot(self.weights, inputs) + self.bias
        return np.maximum(0,output)
    
if __name__ == "__main__":
    weights = [[1,1], [2,0]]
    bias = [0.1, 0.1]
    inputs = [1,2]
    layer = LayerClass(weights, bias)

    print(layer.forward(inputs))
