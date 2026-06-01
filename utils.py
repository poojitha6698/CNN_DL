import torch
import torch.nn as nn

from PIL import Image

from torchvision import transforms


class PetCNN(nn.Module):

    def __init__(self):
        super(PetCNN, self).__init__()

        self.conv_layers = nn.Sequential(

            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 14 * 14, 512),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(512, 2)
        )

    def forward(self, x):

        x = self.conv_layers(x)
        x = self.fc_layers(x)

        return x


def load_model():

    model = PetCNN()

    model.load_state_dict(
        torch.load(
            "save_models/pet_cnn_model.pth",
            map_location=torch.device("cpu")
        )
    )

    model.eval()

    return model


def predict_image(model, image):

    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor()
    ])

    img = transform(image)

    img = img.unsqueeze(0)

    with torch.no_grad():

        output = model(img)

        prediction = torch.argmax(
            output,
            dim=1
        )

    classes = ['Cat', 'Dog']

    return classes[prediction.item()]