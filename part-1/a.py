# Neuron w/o numpy

class NeuronSimple:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def forward(self, inputs):
        if len(inputs) != len(self.weights):
            raise ValueError("Input size must match weights size")

        total = 0
        for w, x in zip(self.weights, inputs):
            total += w * x

        total += self.bias
        return self.activate(total)

    def activate(self, x):
        return max(0, x)

# Neuron with numpy
import numpy as np

class Neuron:
    def __init__(self, weights, bias):
        self.weights = np.array(weights)
        self.bias = bias

    def forward(self, inputs):
        inputs = np.array(inputs)
        if inputs.shape != self.weights.shape:
            raise ValueError("Input size must match weights size")
        total = np.dot(self.weights, inputs) + self.bias
        return self.activate(total)

    def activate(self, x):
        return max(0, x) # ReLU

if __name__ == "__main__":
    inputs = [1, 2, 3]
    weights = [0.5, 0.2, 0.1]
    bias = 1

    simple_neuron = NeuronSimple(weights, bias)
    numpy_neuron = Neuron(weights, bias)

    print(simple_neuron.forward(inputs))
    print(numpy_neuron.forward(inputs))