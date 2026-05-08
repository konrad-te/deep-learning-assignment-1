import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# device (gpu if available, else cpu)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("using device:", device)


# model
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 64)
        self.layer2 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.layer1(x))
        x = self.layer2(x)
        return x


if __name__ == "__main__":

    # load data
    transform = transforms.ToTensor()

    train_set = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)


    # setup
    model = Model().to(device)  # move model to gpu
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


    # training
    for epoch in range(3):
        for images, labels in train_loader:

            # move data to gpu
            images = images.to(device)
            labels = labels.to(device)
            pred = model(images)
            loss = loss_fn(pred, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"epoch {epoch+1} done")