import torch
import torchvision
from dataset import Dataset
from torchvision.models import resnet18
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import data_transform



transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], 
                             [0.229, 0.224, 0.225])
    ])


model = resnet18(pretrained=False)
num_features = model.fc.in_features

#replace last layer by classification head
model.fc = nn.Linear(num_features, 2)

checkpoint = torch.load("C:/Users/lekyo/OneDrive/Documents/ESIR3/Training/coursera/Module9/final_project/models/model.pth", weights_only=True)
#model.load_state_dict(checkpoint['model_state_dict'])
model.load_state_dict(checkpoint)
model.eval()

#input = "C:/Users/lekyo/OneDrive/Documents/ESIR3/Training/coursera/Module9/final_project/data/chest_xray/test/NORMAL/IM-0001-0001.jpeg"
#
#input = Image.open(input)
#input_tens = transform(input)
#
#print(f"Shape de l'entrée test: {input_tens.shape}")
#
#outputs = model(input_tens.unsqueeze(0))
#
#_, ind = torch.max(outputs, dim=1)

#if  ind == 0: 
#    print(f"L'image présente un patient NORMAL")
#    img_np = input_tens.numpy()
#    #print(img_np.shape)
#    plt.imshow(img_np[0, :, :], cmap="gray")
#    plt.title("L'image présente un patient NORMAL")
#    plt.show()
#elif ind == 1:
#    print(f"L'image présente un patient ayant la PNEUMONIE")
#    img_np = input_tens.numpy()
#    plt.imshow(img_np[0, :, :], cmap="gray")
#    plt.title("L'image présente un patient ayant la PNEUMONIE")
#    plt.show()

def accuracy(pred_ind, real_ind):
    cnt = 0
    if pred_ind == real_ind:
        cnt = 1
    else:
        cnt = 0
    return cnt 


batch_size = 4
test_set = Dataset("C:/Users/lekyo/OneDrive/Documents/ESIR3/Training/coursera/Module9/final_project/data/chest_xray/test", transform=data_transform["test"])
test_loader = DataLoader(test_set, batch_size=batch_size)

true_pos = 0
for idx, (imgs, labels) in enumerate(test_loader):
    #input_batch = Image.open(imgs) 
    #input_batch_tens = transform(input_batch)
    #print(f"Input's shape : {imgs.shape} | Label's shape : {labels.shape}") 
    outputs_batch = model(imgs)
    _, ind = torch.max(outputs_batch, dim=1)

    
    #print(f"Shape of ind : {ind.shape}") 4 

    #if  ind == 0: 
    #    print(f"L'image présente un patient NORMAL")
    #    img_np = input_batch_tens.numpy()
    #    #print(img_np.shape)
    #    plt.imshow(img_np[0, :, :], cmap="gray")
    #    plt.title("L'image présente un patient NORMAL")
    #    plt.show()
    #    #for i in range(batch_size):
#
    #elif ind == 1:
    #    print(f"L'image présente un patient ayant la PNEUMONIE")
    #    img_np = input_batch_tens.numpy()
    #    plt.imshow(img_np[0, :, :], cmap="gray")
    #    plt.title("L'image présente un patient ayant la PNEUMONIE")
    #    plt.show()

    for idx, (i, lab) in enumerate(zip(ind, labels)):
        true_pos += accuracy(i, lab)
        if i == 0: 
            print(f"L'image présente un patient NORMAL")
            img_np = imgs.numpy()
            #print(img_np.shape)
            plt.imshow(img_np[idx, 0, :, :], cmap="gray")
            plt.title("L'image présente un patient NORMAL")
            #plt.show()

        elif i == 1:
            print(f"L'image présente un patient ayant la PNEUMONIE")
            img_np = imgs.numpy()
            plt.imshow(img_np[idx, 0, :, :], cmap="gray")
            plt.title("L'image présente un patient ayant la PNEUMONIE")
            #plt.show()


print(f"L'accuracy de notre modele est de : {((true_pos / (len(test_loader) * batch_size)) * 100)} %")
