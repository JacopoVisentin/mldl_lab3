import torch
import wandb
from itertools import islice
from torch import nn
from models.customnet import CustomNet
from eval import validate
from dataset.tiny_imagenet import get_dataloader
from checkpoints.visualization import plot_predictions


def train(epoch, model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        outputs = model(inputs) # obtain the prediction scores
        loss = criterion(outputs, targets) # calculate cross entropy loss from prediction vs target
        optimizer.zero_grad() # initialise gradients
        loss.backward() # backward propagation to calculate the gradients
        optimizer.step() # calculate loss from gradients and update the weights based on the loss

        running_loss += loss.item()
        _, predicted = outputs.max(1) # this is the index of the max output of the fc layer which is the predicted class
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch} | Batch {batch_idx}/{len(train_loader)}", flush=True)

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100. * correct / total
    print(f'Train Epoch: {epoch} Loss: {train_loss:.6f} Acc: {train_accuracy:.2f}%')
    return train_loss, train_accuracy

def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    train_loader, val_loader = get_dataloader('..', batch_size=32)

    model = CustomNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    num_epochs = 1
 
    train_batches = list(islice(train_loader, 3))
    val_batches = list(islice(val_loader, 3))

    # for epoch in range(1, num_epochs + 1):
    #     train(epoch, model, train_loader, criterion, optimizer, device)
    #     val_loss, val_accuracy = validate(model, val_loader, criterion, device)
    #     print(f"Validation Loss: {val_loss:.6f} Acc: {val_accuracy:.2f}%")

    with wandb.init(project="mldl-lab3", mode="offline") as run:
        for epoch in range(1, num_epochs + 1):
            train_loss, train_accuracy = train(
                epoch, model, train_batches, criterion, optimizer, device
            )
            val_loss, val_accuracy = validate(model, val_batches, criterion, device)
            print(f"Validation Loss: {val_loss:.6f} Acc: {val_accuracy:.2f}%")

            run.log({
                "train/loss": train_loss,
                "train/accuracy_pct": train_accuracy,
                "val/loss": val_loss,
                "val/accuracy_pct": val_accuracy,
            }, step=epoch)






    images, targets = next(iter(val_loader))
    class_ids = val_loader.dataset.classes

    model.eval()
    with torch.no_grad():
        outputs = model(images[:4].to(device))
        predicted = outputs.argmax(dim=1)

    for true_idx, pred_idx in zip(targets[:4].tolist(), predicted.tolist()):
        print(f"True: {class_ids[true_idx]} | Predicted: {class_ids[pred_idx]}")
    
    # plot_predictions(images[:4], targets[:4], predicted, class_ids)


if __name__ == "__main__":
    main()