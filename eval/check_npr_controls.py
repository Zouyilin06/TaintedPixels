from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from eval.npr_detector import resnet50, NPR_DIR, PREPROCESS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

native_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

checkpoints = [
    "NPR.pth",
    "model_epoch_last_3090.pth"
]

controls = Path("test_samples/npr_controls")

for name in checkpoints:
    print("\nCHECKPOINT:", name)

    checkpoint = torch.load(
        NPR_DIR / name,
        map_location="cpu"
    )

    state = checkpoint.get("model", checkpoint)

    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
    }

    model = resnet50(num_classes=1)

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        print("Checkpoint architecture mismatch:", e)
        continue

    model = model.to(device).eval()

    for mode, transform in [
        ("resize256", PREPROCESS),
        ("native", native_transform)
    ]:
        print("\nPreprocessing:", mode)

        for label in ["real", "fake"]:
            image = Image.open(
                controls / f"{label}.png"
            ).convert("RGB")

            x = transform(image).unsqueeze(0)

            h, w = x.shape[-2:]
            x = x[:, :, :h-h%2, :w-w%2]

            with torch.inference_mode():
                score = torch.sigmoid(
                    model(x.to(device))
                ).item()

            print(
                f"{label}: fake_score={score:.10f}"
            )

    del model
    torch.cuda.empty_cache()
