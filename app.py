import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F

from utils import load_model

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="🐶🐱 Pet Image Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e293b,
        #334155
    );
}

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e293b,
        #334155
    );
}

.title {
    text-align: center;
    color: white;
    font-size: 50px;
    font-weight: bold;
    margin-bottom: 0px;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 20px;
    margin-bottom: 30px;
}

.glass {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(15px);
    border-radius: 20px;
    padding: 25px;
    box-shadow: 0px 8px 32px rgba(0,0,0,0.3);
}

.metric-box {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}

.prediction {
    font-size: 35px;
    font-weight: bold;
    text-align: center;
    color: #22c55e;
}

.footer {
    text-align: center;
    color: gray;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/616/616408.png",
        width=120
    )

    st.title("Project Info")

    st.markdown("""
### CNN Pet Classifier

This project uses a Convolutional Neural Network (CNN)
trained on the PetImages Dataset.

### Features

✅ Cat vs Dog Classification

✅ Deep Learning (PyTorch)

✅ Streamlit Deployment

✅ Real-time Predictions

✅ Confidence Score
""")

    st.markdown("---")

    st.info(
        "Upload a cat or dog image and the model "
        "will predict its class instantly."
    )

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = load_model()

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.markdown(
    '<div class="title">🐾 Pet Image Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Deep Learning based Cat vs Dog Prediction System</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# FILE UPLOAD
# ---------------------------------------------------

uploaded_file = st.file_uploader(
    "📤 Upload a Pet Image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:

        st.markdown(
            '<div class="glass">',
            unsafe_allow_html=True
        )

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            '<div class="glass">',
            unsafe_allow_html=True
        )

        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor()
        ])

        img_tensor = transform(image)
        img_tensor = img_tensor.unsqueeze(0)

        with torch.no_grad():

            output = model(img_tensor)

            probabilities = F.softmax(
                output,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                1
            )

        classes = ["🐱 Cat", "🐶 Dog"]

        predicted_class = classes[prediction.item()]
        confidence_score = confidence.item() * 100

        st.markdown(
            f"""
            <div class="prediction">
                {predicted_class}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.metric(
            "Confidence Score",
            f"{confidence_score:.2f}%"
        )

        st.progress(
            float(confidence_score / 100)
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("<br><br>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="footer">
        Developed using PyTorch • CNN • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)