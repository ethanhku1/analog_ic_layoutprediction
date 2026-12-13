import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

NUM_EPOCHS = 10
BATCH_SIZE = 100
LEARNING_RATE = 0.01

raw = pd.read_csv("miller_ota_features.csv")
X = raw.filter(regex="^device_|geom_").to_numpy(dtype=float)
# X = raw.filter(regex="^device_|geom_").to_numpy(dtype=float)
y = raw[["pex_1", "pex_2", "pex_3"]].to_numpy(dtype=float)

scaler = StandardScaler()
scaler.fit(X[:10418])
X = scaler.transform(X)

X = torch.tensor(X, dtype = torch.float32)
y = torch.tensor(y, dtype=torch.float32)


class VGG(nn.Module):
    def __init__(self):
        super(VGG, self).__init__()
        self.conv = nn.Sequential(
            # Every convolutional layer below has filter size 3 and padding 1 (so
            # it keeps the image size) and is followed by a batch normalization
            # layer and a ReLU, i.e., "convolutional layer" stands for the three
            # modules
            #     nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            #     nn.BatchNorm2d(out_channels),
            #     nn.ReLU(),
            # Every max-pooling layer is nn.MaxPool2d(kernel_size=2, stride=2),
            # which halves the image size. Separate the modules with commas.

            # Stage 1 (image size 32 -> 16)
            # TODO: convolutional layer, input channels 3, output channels 8, filter size 3
            nn.Conv2d (3, 8, 3, padding = 1),
            nn.BatchNorm2d (8),
            nn.ReLU(),
            # TODO: max-pooling layer, size 2
            nn.MaxPool2d(2, 2),

            # Stage 2 (image size 16 -> 8)
            # TODO: convolutional layer, input channels 8, output channels 16, filter size 3
            nn.Conv2d (8, 16, 3, padding = 1),
            nn.BatchNorm2d (16),
            nn.ReLU(),
            # TODO: max-pooling layer, size 2
            nn.MaxPool2d(2, 2),

            # Stage 3 (image size 8 -> 4)
            # TODO: convolutional layer, input channels 16, output channels 32, filter size 3
            nn.Conv2d (16, 32, 3, padding = 1),
            nn.BatchNorm2d (32),
            nn.ReLU(),
            # TODO: convolutional layer, input channels 32, output channels 32, filter size 3
            nn.Conv2d (32, 32, 3, padding = 1),
            nn.BatchNorm2d (32),
            nn.ReLU(),
            # TODO: max-pooling layer, size 2
            nn.MaxPool2d(2, 2),

            # Stage 4 (image size 4 -> 2)
            # TODO: convolutional layer, input channels 32, output channels 64, filter size 3
            nn.Conv2d (32, 64, 3, padding = 1),
            nn.BatchNorm2d (64),
            nn.ReLU(),
            # TODO: convolutional layer, input channels 64, output channels 64, filter size 3
            nn.Conv2d (64, 64, 3, padding = 1),
            nn.BatchNorm2d (64),
            nn.ReLU(),
            # TODO: max-pooling layer, size 2
            nn.MaxPool2d(2, 2),

            # Stage 5 (image size 2 -> 1)
            # TODO: convolutional layer, input channels 64, output channels 64, filter size 3
            nn.Conv2d (64, 64, 3, padding = 1),
            nn.BatchNorm2d (64),
            nn.ReLU(),
            # TODO: convolutional layer, input channels 64, output channels 64, filter size 3
            nn.Conv2d (64, 64, 3, padding = 1),
            nn.BatchNorm2d (64),
            nn.ReLU(),
            # TODO: max-pooling layer, size 2
            nn.MaxPool2d(2, 2),
        )
        self.fc = nn.Sequential(
            # A fully-connected layer is nn.Linear(in_features, out_features).
            # TODO: fully-connected layer (64 -> 64), followed by a ReLU
            nn.Linear(64, 64),
            nn.ReLU(),
            # TODO: fully-connected layer (64 -> 64), followed by a ReLU
            nn.Linear(64, 64),
            nn.ReLU(),
            # TODO: fully-connected layer (64 -> 10)
            nn.Linear(64, 10),
            # nn.ReLU()
        )

    def forward(self, x):
        x = self.conv(x)        # N x 64 x 1 x 1
        x = x.view(-1, 64)      # flatten: N x 64
        x = self.fc(x)          # N x 10 scores (softmax is in the loss)
        return x


def train(trainloader, net, criterion, optimizer, device):
    net.train()
    for epoch in range(NUM_EPOCHS):
        start = time.time()
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()               # reset the gradients
            outputs = net(images)               # forward pass
            loss = criterion(outputs, labels)   # cross-entropy loss of the mini-batch
            loss.backward()                     # backward pass (backpropagation)
            optimizer.step()                    # one step of mini-batch SGD
            running_loss += loss.item()
        print('epoch %2d/%d   training loss %.3f   time %.1f s'
              % (epoch + 1, NUM_EPOCHS, running_loss / len(trainloader), time.time() - start))
    print('Finished training')


def test(testloader, net, device):
    net.eval()      # batch normalization uses its running statistics at test time
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print('Accuracy of the network on the %d test images: %.2f %%'
          % (total, 100.0 * correct / total))


def main():
    torch.manual_seed(453)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu') # i think mac uses mps instead of cuda

    # scale the pixel values from [0, 1] to [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = TensorDataset(X[:10418], y[:10418])
    validationset = TensorDataset(X[10418:12648], y[10418:12648])
    testset = TensorDataset(X[12648:], y[12648:])
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
    validationloader = torch.utils.data.DataLoader(validationset, batch_size=BATCH_SIZE, shuffle=False)
    testloader = torch.utils.data.DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)

    net = VGG().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=LEARNING_RATE, momentum=0.9)

    train(trainloader, net, criterion, optimizer, device)
    test(testloader, net, device)


if __name__ == '__main__':
    main()