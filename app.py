import gradio as gr
import torch
import torch.nn as nn
import torchvision.models as models
import librosa
import numpy as np

# ---- Model ----
class PretrainedEfficientNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )
        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features, 10
        )

    def forward(self, x):
        return self.model(x)

# ---- Load ----
model = PretrainedEfficientNet()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# ---- Labels ----
maps = {
0:"blues",1:"classical",2:"country",3:"disco",4:"hiphop",
5:"jazz",6:"metal",7:"pop",8:"reggae",9:"rock"
}

# ---- Preprocessing (MATCH TRAINING EXACTLY) ----
def preprocess(audio_path):
    sr = 22050
    duration = 30
    samples = sr * duration

    y, _ = librosa.load(audio_path, sr=sr)

    # pad / trim EXACTLY like training
    if len(y) < samples:
        y = np.pad(y, (0, samples - len(y)))
    else:
        y = y[:samples]

    # mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,
        hop_length=512
    )

    mel = librosa.power_to_db(mel)

    # normalization (same as training)
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)

    # shape → (1,3,H,W)
    mel = torch.tensor(mel).float()
    mel = mel.unsqueeze(0).repeat(3,1,1)
    mel = mel.unsqueeze(0)

    return mel

# ---- Predict ----
def predict(audio):
    x = preprocess(audio)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)[0]

    return {maps[i]: float(probs[i]) for i in range(10)}

# ---- UI ----
interface = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath"),
    outputs=gr.Label(),
    title="Music Genre Classifier (EfficientNet)",
    description="Upload a 30-second audio clip"
)

interface.launch()