# VaniCure

**Offline AI-powered respiratory screening for low-resource clinics.**

VaniCure listens to a patient's cough or breathing and flags potential early signs of **Tuberculosis** and **Asthma** — entirely on-device, with no audio ever leaving the clinic. It's built for health workers in rural or low-connectivity settings who need a fast, privacy-safe first pass before referring a patient onward.

---

## Why VaniCure exists

Respiratory screening tools are often cloud-dependent, expensive, or require lab infrastructure that just isn't available in many rural clinics. VaniCure runs its entire inference pipeline locally — no internet required after setup — so a health worker with a laptop and a microphone can get a risk signal in seconds.

## What it does

- **Records or accepts an uploaded audio clip** (cough, breathing) from a patient
- **Runs three independent AI models** on that audio and combines their outputs
- **Produces a risk score** for TB, Asthma, or Normal, plus a recommended next step
- **Asks short multilingual follow-up questions** (Hindi, Gujarati, Marathi, English) to add context
- **Stores everything locally** — patient history, scores, exportable as CSV
- **Watches for clusters** of high-risk cases and raises an outbreak alert if it sees one

## The model pipeline

| Model | Role | Notes |
|---|---|---|
| **PANNs (CNN14)** | Deep, general-purpose audio feature extractor | Trained on AudioSet, repurposed here for respiratory cues |
| **YAMNet** | Lightweight, fast first-pass classifier | MobileNet-based, runs almost instantly |
| **CNN-BiLSTM (custom)** | Purpose-built respiratory classifier | CNN for spatial features + BiLSTM for temporal patterns, >0.87 F1 on test data |

Each model's output is blended into a weighted risk score (cough, wheeze, breathing, and throat-clearing probabilities feed into separate TB and Asthma formulas), then averaged across all three for a final verdict.

## Stack

**Frontend** — React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide icons, browser `localStorage` for persistence

**Backend** — FastAPI + Uvicorn on Python 3.11

**ML** — PyTorch, TensorFlow, librosa for audio feature extraction (Mel-spectrograms, MFCCs)

## How a request flows through the system

1. Health worker registers the patient and records/uploads audio in the React app
2. Audio is POSTed to the FastAPI backend
3. The backend resamples and extracts features per model (each model expects a different sample rate)
4. PANNs, YAMNet, and the CNN-BiLSTM each score the clip independently
5. Scores are combined into TB / Asthma / Normal probabilities
6. A short multilingual triage chat fills in any missing context
7. Final ensemble result is shown, saved locally, and checked against outbreak thresholds

## Running it locally

You'll need two terminals — one for the backend, one for the frontend.

**Backend**
```bash
cd server
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
> First-time setup may need `python download_models.py` to pull the PANNs checkpoint.

**Frontend**
```bash
cd client
npm install
npm run dev
```

Then open `http://localhost:3000`.

## Training your own CNN-BiLSTM model (optional)

The third model is fully retrainable if you have your own labeled respiratory data.

1. Drop `.wav` files into `server/data/coswara_raw/{healthy, tb, asthma}/`
2. Generate features:
```bash
   cd server/model_training
   python preprocess.py
```
3. Train:
```bash
   python train.py
```
4. Once `cnn_bilstm.pth` lands in `server/checkpoints/`, restart the backend — it auto-detects the checkpoint and marks Model 3 as **Live**.

## Disclaimer

VaniCure is a research and educational screening aid — **not** a certified diagnostic device. All flagged results should be confirmed through proper clinical evaluation.

---

*Built for research and pilot deployment in resource-constrained healthcare settings.*