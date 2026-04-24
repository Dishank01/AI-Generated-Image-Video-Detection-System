import streamlit as st
from PIL import Image
from torchvision import transforms, models
import torch
import torch.nn as nn
import cv2
import tempfile

# -----------------------------
# Load Model
# -----------------------------
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load("deepfake_model.pth", map_location="cpu"))
model.eval()

# -----------------------------
# Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# UI
# -----------------------------
st.title("AI-Generated Video/Image Detection System")

st.markdown("""
Upload an **image or video** to detect whether it is **Real or Fake**.
""")

uploaded_file = st.file_uploader(
    "Upload Image or Video",
    type=["jpg", "jpeg", "png", "mp4"]
)

label_map = {0: "Fake", 1: "Real"}

# -----------------------------
# Processing
# -----------------------------
if uploaded_file is not None:

    file_type = uploaded_file.type

    # =============================
    # IMAGE CASE
    # =============================
    if "image" in file_type:

        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        img_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(img_tensor)
            _, predicted = torch.max(output, 1)
            confidence = torch.softmax(output, dim=1)[0][predicted].item()

        st.success(f"Prediction: {label_map[predicted.item()]}")
        st.write(f"Confidence: {confidence*100:.2f}%")

    # =============================
    # VIDEO CASE
    # =============================
    elif "video" in file_type:

        st.write("Processing video...")

        # Save temp video
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile.name)

        frames = []
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if count % 10 == 0:  # take every 10th frame
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame).convert("RGB")
                frames.append(image)

            count += 1

        cap.release()

        st.write(f"Frames extracted: {len(frames)}")

        predictions = []

        # Process only first few frames for speed
        for img in frames[:5]:

            img_tensor = transform(img).unsqueeze(0)

            with torch.no_grad():
                output = model(img_tensor)
                _, pred = torch.max(output, 1)

            predictions.append(pred.item())

        # Majority voting
        final_pred = max(set(predictions), key=predictions.count)

        st.success(f"Final Prediction: {label_map[final_pred]}")