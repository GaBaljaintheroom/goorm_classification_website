import torch
import torch.nn.functional as F
from transformers import ConvNextForImageClassification, ConvNextConfig
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

CLASSES = ["high", "middle", "low", "vertical"]
MODEL_REPO = "parkmelon/cloud-classifier"
MODEL_FILE = "cloud_classification.pt"

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model() -> ConvNextForImageClassification:
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    config = ConvNextConfig(num_labels=4)
    model = ConvNextForImageClassification(config)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict(model: ConvNextForImageClassification, image: Image.Image) -> dict:
    if image.mode != "RGB":
        image = image.convert("RGB")

    tensor: torch.Tensor = TRANSFORM(image)  # type: ignore[assignment]
    tensor = tensor.unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor).logits
        probs = F.softmax(logits, dim=1).squeeze(0)

    results = [
        {"label": label, "probability": round(prob.item() * 100, 2)}
        for label, prob in zip(CLASSES, probs)
    ]
    results.sort(key=lambda x: x["probability"], reverse=True)

    return {
        "prediction": results[0]["label"],
        "confidence": results[0]["probability"],
        "all_probabilities": results,
    }
