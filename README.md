# Oral Hygiene Awareness Helper (Streamlit + PyTorch)

A beginner-friendly, free-tier web app built with **Streamlit** and a fine-tuned **EfficientNet-B0** (`efficientnet_b0_oral.pt`) model trained on the Kaggle Oral Image Dataset (`jhirshaikh/oral-image-dataset`, CC0 license). It displays a predicted oral-health category, confidence score, low-confidence warning when applicable, and general preventive oral-hygiene habits.

> **Important Notice:** For educational and informational purposes only. This project **does not** diagnose conditions, prescribe or recommend medications, or replace professional dental care. Always consult a qualified dentist for any oral health concern.

---

## Project Structure

```text
dental-care-streamlit/
├── app.py                        # Streamlit UI, image preview, confidence & tips display
├── predictor.py                  # Loads model weights + metadata & runs in-memory inference
├── tips.py                       # General preventive hygiene tips & educational disclaimer
├── models/
│   ├── efficientnet_b0_oral.pt   # Trained PyTorch state_dict downloaded from Kaggle
│   └── model_meta.json           # Class index mapping, image size & normalization stats
├── requirements.txt              # Python dependencies
└── README.md                     # Setup, local run & deployment notes