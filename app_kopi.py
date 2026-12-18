import os
from pathlib import Path
from pickle import UnpicklingError

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision import models, transforms


CHECKPOINT_PATH = Path(
    os.environ.get("KOPI_CHECKPOINT") or Path(__file__).with_name("best_model.pt")
)

LABELS = {
    "miner": "Pengorok daun",
    "rust": "Karat daun",
    "phoma": "Bercak daun Phoma",
}
MAX_UPLOAD_BYTES = 20 * 1024**2


@st.cache_resource
def load_model(checkpoint_path, modified_ns):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["variant"] != "EfficientNet-B4" or list(checkpoint["labels"]) != list(LABELS):
        raise ValueError("Varian atau urutan label checkpoint tidak sesuai.")
    model = models.efficientnet_b4(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABELS))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_size = checkpoint["image_size"]
    padding_color = tuple(checkpoint["padding_color"])
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
    ])
    return model, image_size, padding_color, transform, float(checkpoint["threshold"])


def main():
    st.set_page_config(page_title="Klasifikasi Daun Kopi", layout="centered")
    st.title("Klasifikasi Gangguan Daun Kopi")
    st.write("Unggah satu foto daun kopi untuk melihat skor pengorok daun, karat daun, dan bercak daun Phoma.")
    uploaded = st.file_uploader(
        "Foto daun kopi",
        type=["jpg", "jpeg", "png"],
        help="Gunakan foto satu daun utuh dengan latar polos seperti citra penelitian.",
    )
    if uploaded is None:
        return
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("Pilih foto berukuran paling besar 20 MB.")
        return
    try:
        with Image.open(uploaded) as source:
            if source.width * source.height > 30_000_000:
                st.error("Resolusi foto terlalu besar. Gunakan foto di bawah 30 megapixel.")
                return
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("Foto tidak bisa dibaca. Pilih file JPG atau PNG yang dapat dibuka.")
        return

    preview = image.copy()
    preview.thumbnail((660, 360))
    st.image(preview, caption="Foto yang diunggah")
    if not st.button("Analisis foto", type="primary"):
        return

    try:
        model, image_size, padding_color, transform, threshold = load_model(
            CHECKPOINT_PATH, CHECKPOINT_PATH.stat().st_mtime_ns
        )
    except FileNotFoundError:
        st.error("Checkpoint tidak ditemukan. Periksa CHECKPOINT_PATH di app_kopi.py.")
        return
    except (UnpicklingError, RuntimeError, OSError, KeyError, ValueError) as error:
        st.error("Checkpoint tidak bisa dimuat. Periksa apakah file sesuai dengan eksperimen.")
        st.caption(str(error))
        return

    with st.spinner("Menganalisis foto..."):
        model_input = ImageOps.pad(
            image,
            (image_size, image_size),
            method=Image.Resampling.BICUBIC,
            color=padding_color,
        )
        batch = transform(model_input).unsqueeze(0)
        with torch.inference_mode():
            scores = model(batch).sigmoid().squeeze(0).tolist()

    st.subheader("Hasil klasifikasi")
    positive_labels = [
        name for name, score in zip(LABELS.values(), scores) if score >= threshold
    ]
    if positive_labels:
        st.write("Prediksi positif — " + ", ".join(positive_labels))
    else:
        st.info("Ketiga skor berada di bawah ambang prediksi.")

    for column, (name, score) in zip(st.columns(len(LABELS)), zip(LABELS.values(), scores)):
        with column:
            st.metric(name, f"{score:.1%}")
            st.caption("Positif" if score >= threshold else "Negatif")
    st.caption(
        f"EfficientNet-B4 · seed 2026 · ambang {threshold:.0%} per label. "
        "Hasil prediksi dapat digunakan untuk membantu peninjauan foto."
    )
    with st.expander("Lihat citra yang masuk ke model"):
        st.image(model_input, caption=f"Hasil resize dan padding ({image_size} × {image_size} pixel)")


if __name__ == "__main__":
    main()
