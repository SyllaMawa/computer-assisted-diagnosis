import torch
from dataset import Dataset, data_transform
from torchvision import datasets, transforms, models
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import resnet18



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#training avec resnet
model = resnet18(pretrained=True) 
num_features = model.fc.in_features

#replace last layer by classification head
model.fc = nn.Linear(num_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

train_set = Dataset(root_dir="C:/Users/lekyo/OneDrive/Documents/ESIR3/Training/coursera/Module9/final_project/data/chest_xray/train", transform=data_transform["train"])
dataloader_train = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=0)

val_set = Dataset(root_dir="C:/Users/lekyo/OneDrive/Documents/ESIR3/Training/coursera/Module9/final_project/data/chest_xray/val", transform=data_transform["val"])
dataloader_val = DataLoader(val_set, batch_size=4, shuffle=True, num_workers=0)

writer = SummaryWriter("v1")


def train(model, criterion, optimizer, num_epochs=25):
    model.train()
    

    for epoch in tqdm(range(num_epochs)):
        running_loss = 0.0
        running_corrects = 0
        for idx, (batch_img, batch_label) in enumerate(dataloader_train):
            batch_img = batch_img.to(device)
            batch_label = batch_label.to(device)

            optimizer.zero_grad()
            outputs = model(batch_img)
            _, index_pred = torch.max(outputs, dim=1)

            loss = criterion(outputs, batch_label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_img.size(0)
            running_corrects += torch.sum(index_pred == batch_label.data)

            if idx % 8 == 0:
                writer.add_images("Batches_images/train", batch_img)
        #writer
        epoch_loss = running_loss / len(dataloader_train)
        epoch_corrects = running_corrects / len(dataloader_train)
        writer.add_scalar("loss/train", epoch_loss, global_step=epoch)
        writer.add_scalar("corrects/train", epoch_corrects, global_step=epoch)
        

        if epoch % 2 == 0:
            model.eval()
            running_loss_val = 0.0
            running_corrects_val = 0
            for idx_val, (batch_img_val, batch_label_val) in enumerate(dataloader_val):
                with torch.no_grad():
                    batch_img_val = batch_img_val.to(device)
                    batch_label_val = batch_label_val.to(device)

                    outputs_val = model(batch_img_val)
                    _, index_pred_val = torch.max(outputs_val, dim=1)

                    loss_val = criterion(outputs_val, batch_label_val)


                    running_loss_val += loss_val.item() * batch_img_val.size(0)
                    running_corrects_val += torch.sum(index_pred_val == batch_label_val.data)

                    if idx % 2 == 0:
                        writer.add_images("Batches_images/val", batch_img_val)

            #writer
            epoch_loss_val = running_loss_val / len(dataloader_val)
            epoch_corrects_val = running_corrects_val / len(dataloader_val)
            writer.add_scalar("loss/eval", epoch_loss_val, global_step=(epoch//2))
            writer.add_scalar("corrects/eval", epoch_corrects_val, global_step=(epoch//2))

        if epoch % 5 == 0:
            torch.save(model.state_dict(), f"C:/Users/lekyo/OneDrive/Documents/ESIR3/Training/coursera/Module9/final_project/models/model{epoch}.pth")

#training loop

train(model=model, criterion=criterion, optimizer=optimizer, num_epochs=10)
writer.flush()
writer.close()


