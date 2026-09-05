# imports 
import torch # core library 
from torch import nn # handles neural net built-ins such as layers, loss functions...   
from torch.utils.data import DataLoader # batches and shuffles the dataset 
from torchvision import datasets # a collection of datasets, we are using the fashion one for this example 
from torchvision.transforms import v2 # tools for preprocessing the images. saves a ton of time, in the last project this took ages

import os

import matplotlib.pyplot as plt


# Download training data from open datasets.
training_data = datasets.FashionMNIST(
    root="data",
    train=True, # defined training split of 6:1 is used, that is, 60,000 test images and 10,000 training images for learning 
    download=True, # download all of the images if theyre not already at root 
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]), # preprocessing stage
)

# Download test data from open datasets.
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
    # the transform part is responsible for chaining multiple transforms together 
    # they are - converting the image to a torch image tensor -> converting it to a 32 bit float -> rescales pixel values 
    # from 0-255 to 0-1.0
)

# take a batch size of 64 labels and images, same as in the previious project I looked at, except I used 1000

batch_size = 64 

# create data loaders 
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)

for X, y in test_dataloader: # X = images, y = labels!
    print(f"Shape of X [N, C, H, W]: {X.shape}") # output is Shape of X [N, C, H, W]: torch.Size([64, 1, 28, 28])
                                                 # what this really means is we have a batch of 64, with 1 colour channel (greyscale)
                                                 # and the image is 28 x 28 pixels 
    print(f"Shape of y: {y.shape} {y.dtype}") 
    break

# ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ #
# ~~~~~~~~~~ Creation of the Model ~~~~~~~~~~ #
# ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~ 

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device") # checking to see if there is a better option than using a CPU since GPUs are better suited for this
# ... sort of thing 

class NeuralNetwork(nn.Module): # the class is a subclass of nn.Module - gives a lot of built in stuff to use 
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten() # -> take the input of shape (N, C, H, W) and collapse everything to (N, 784)
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(), 
            nn.Linear(512,10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
print(model)

# theory: 
# a logit is not a probability yet, a logit can be negative and they do not sum to any helpful value like 1. All logits will tell you
# is what is currently favoured, for example if 3 had a logit value of 4.0 (in the MNIST context), then this is the most favoured number
# 
# to get a probability from this we would need to apply something like the softmax which would convert this to a probability 
# 
# why didnt I use a softmax in the MNIST project?? 
#  -> we used mean square error which is a loss function. It measures how wrong a prediction is against the ground truth, the associated
# label, in the context of my MNIST project
# 
# Softmax transforms logits to probabilities, it is simply a function that normalises the logit -> probability  

# optimisation of the model parameters 

# ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ #
# ~~~~~~~~~~ Optimisation of the Model Parameters ~~~~~~~~~~ #
# ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~~~~~~~~~~ ~ 


# use cross entropy loss to transform the probabilities into a weight correction

loss_fn = nn.CrossEntropyLoss()
optimiser = torch.optim.SGD(model.parameters(), lr=1e-3) # -> optimiser = an object that updates parameters using their gradients

# Remember, in one training loop: 
# the model makes predictions on the dataset -> it backpropagates the prediction error -> it updates the models parameters 

def train(dataloader, model, loss_fn, optimiser): # take in the data, the model, how to measure the error and how to apply updates 
    size = len(dataloader.dataset) # the total number of samples in the dataset, NOT the batch size (yet)
    model.train()

    for batch, (X,y) in enumerate(dataloader):
        X,y = X.to(device), y.to(device)

        # compute the prediction error 
        pred = model(X) # the output of pred will be a (64, 10) -> 10 scores per image for 64 images in the batch
        loss = loss_fn(pred, y) # apply cross entropy loss to the predidtion and label

        # backpropagation
        loss.backward()
        optimiser.step()
        optimiser.zero_grad()

        if batch % 100 == 0: # every 100th batch - print an update 
            loss, current = loss.item(), (batch + 1) * len(X) # batch index + 1 multiplied by the batch size gives the amount of images processed
            print(f"loss: {loss:>7f} [{current:>5d}/{size:>5d}]")

            # note that .item() is a PyTorch built-in that returns the value of a tensor as a standard number. it only 
            # works for tensors that contain one element 

# check the models performance against the test data as well, and not purely the training data: 

def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()

    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item() # ? 
            correct += (pred.argmax(1) == y).type(torch.float).sum().item() # ? 
    test_loss /= num_batches
    correct /= size
# print the models test loss and accuracy during each epoch
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>9f} \n")
    return test_loss, correct 



# why do we not have an optimiser.xyz() for the test function? 
# -> this would defeat the purpose entirely. we update the weights only on the training data so that the model can prepare for the 
# -> test case. if we applied an optimiser function here we would be letting the model learn the exact data we are using to judge it.
# -> the end result would be a dishonest and inflated accuracy number which is not reflective of the network 


store_test_loss = []
store_test_accuracy = []

epochs = 5
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimiser)
    test_loss, test_acc = test(test_dataloader, model, loss_fn)
    
    store_test_loss.append(test_loss)
    store_test_accuracy.append(test_acc)

print("Done!")

# saving models: 

torch.save(model.state_dict(), "model.pth")
print("Saved PyTorch Model State to model.pth")

# loading models -> re creates the model structure and loads the state dictionary we saved into it 

model = NeuralNetwork().to(device)
model.load_state_dict(torch.load("model.pth", weights_only=True))

# make class predictions: 

classes = [ 
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",    
]

model.eval()
x,y = test_data[0][0], test_data[0][1]
with torch.no_grad():
    x = x.to(device)
    pred = model(x)
    predicted, actual = classes[pred[0].argmax(0)], classes[y]
    print(f'Predicted: "{predicted}", Actual: {actual}"')


# plot data 

epoch_range = range(1, epochs + 1)
fig, axes = plt.subplots(1, 2, figsize=(10, 4)) # the way this works is just like matlab 

axes[0].plot(epoch_range, store_test_loss)
axes[0].set_title("Test Loss")
axes[0].set_xlabel("Epoch Number")
axes[0].set_ylabel("Loss")

axes[1].plot(epoch_range, store_test_accuracy)
axes[1].set_title("Test Accuracy")
axes[1].set_xlabel("Epoch Number")
axes[1].set_ylabel("Accuracy")

plt.show()

# interestingly the 
