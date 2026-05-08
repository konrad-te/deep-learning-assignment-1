import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# model
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 64)  # 784 inputs (28x28 image) -> 64 neurons
        self.layer2 = nn.Linear(64, 10)   # 64 -> 10 outputs (digits 0-9)

    def forward(self, x):
        x = x.view(-1, 784)          # flatten image into 1d vector
        x = torch.relu(self.layer1(x))  # first layer + remove negatives
        x = self.layer2(x)           # second layer gives scores for each digit
        return x

if __name__ == "__main__":

    # load data
    transform = transforms.ToTensor()  # convert images to numbers

    train_set = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=64,
        shuffle=True
    )  # load data in small batches

    # setup
    model = Model()  # create model

    loss_fn = nn.CrossEntropyLoss()  # measure how wrong predictions are
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # update weights

    # training
    for epoch in range(3):  # repeat learning multiple times
        for images, labels in train_loader:  # go through data batch by batch

            pred = model(images)          # model makes predictions
            loss = loss_fn(pred, labels)  # compare with correct answer
            optimizer.zero_grad()         # reset previous gradients
            loss.backward()               # figure out what caused the error
            optimizer.step()              # adjust weights to improve

        print(f"epoch {epoch+1} done")    # show progress
        if epoch % 1 == 0:
            print("epoch:", epoch+1, "loss:", loss.item())