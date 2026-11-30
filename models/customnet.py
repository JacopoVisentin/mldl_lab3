# REUSING CODE FROM LAB2

import torch
from torch import nn


# Define the custom neural network
class CustomNet(nn.Module):
    def __init__(self):
        super(CustomNet, self).__init__()

        # Define layers of the neural network
        # REMINDER: out channels = number of feature maps each filter generates
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1, stride=1) # out: (B*64*224*224)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1) #out: (B*128*224*224)
        # Add more layers...        

        self.pool = nn.MaxPool2d((224, 112), 112)
        self.flat = nn.Flatten() # needs to output B*256 for the fc layer
        # fc layer takes in batches of 256 feature values and outputs 200 class scores -> in:(B*256)
        self.fc1 = nn.Linear(256, 200) # 200 is the number of classes in TinyImageNet


    def forward(self, x):
        # Define forward pass
        # x has dimensions (B x 3 x 224 x 224) = one batch of B images
        # it goes forwards and applies a conv layer followed by a relu
        x = self.conv1(x).relu() # out: B x 64 x 224 x 224
        x = self.conv2(x).relu() # out: B x 128 x 224 x 224
        x = self.pool(x) # out: B x 128 x 2 x 1
        x = self.flat(x) # out: B x 256
        x = self.fc1(x) # out: B x 256 scores with the highest pointing towards the predicted class
        return x
