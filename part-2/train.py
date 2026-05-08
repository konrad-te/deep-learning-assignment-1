"""Defines the training loop"""

import torch
import time
import os
import json


def evaluate(model, val_loader, criterion, device):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            # move data to gpu/cpu
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(val_loader)

    accuracy = correct / total

    return avg_loss, accuracy


def train_model(
    model,
    train_loader,
    val_loader,
    config,
    run_id,
    device
):

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    criterion = torch.nn.CrossEntropyLoss()

    best_val_loss = float("inf")

    metrics = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }

    # create folders
    os.makedirs(f"models/{run_id}", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("configs", exist_ok=True)

    start_time = time.time()

    for epoch in range(config["epochs"]):

        model.train()

        total_loss = 0

        for images, labels in train_loader:

            # move data to gpu/cpu
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        # validation
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        metrics["train_loss"].append(train_loss)
        metrics["val_loss"].append(val_loss)
        metrics["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch + 1}/{config['epochs']} "
            f"- Train Loss: {train_loss:.4f} "
            f"- Val Loss: {val_loss:.4f} "
            f"- Val Accuracy: {val_accuracy:.4f}"
        )

        # save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                f"models/{run_id}/best_model.pth"
            )

            print("Best model saved")

        # save checkpoint every epoch
        torch.save(
            model.state_dict(),
            f"models/{run_id}/epoch_{epoch + 1}.pth"
        )

    total_time = time.time() - start_time

    metrics["training_time_seconds"] = total_time

    # save metrics
    with open(f"logs/{run_id}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # save config
    with open(f"configs/{run_id}_config.json", "w") as f:
        json.dump(config, f, indent=4)

    print(f"\nTraining finished in {total_time:.2f} seconds")

    return metrics