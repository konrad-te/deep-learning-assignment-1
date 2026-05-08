import torch
import time

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import CNN
from train import train_model


def get_run_id():
    return f"run_{int(time.time())}"


def main():

    config = {
        "learning_rate": 0.001,
        "weight_decay": 1e-4,
        "epochs": 5,
        "batch_size": 64
    }

    run_id = get_run_id()

    # use gpu if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    # transforms for training data
    train_transform = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1)
        ),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # transforms for validation data
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # training dataset
    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=train_transform
    )

    # validation dataset
    val_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=val_transform
    )

    # dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    # model
    model = CNN().to(device)

    metrics = train_model(
        model,
        train_loader,
        val_loader,
        config,
        run_id,
        device
    )

    print("\nTraining metrics:")
    print(metrics)


if __name__ == "__main__":
    main()