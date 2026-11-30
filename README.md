---
title: CrowdFlow DNA
emoji: 🏃
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# CrowdFlow DNA

**Graph-Based Crowd Interaction Modeling for Predictive Risk Classification**

A team computer vision project that analyzes uploaded crowd videos and classifies localized crowd risk as **Safe**, **Congesting**, or **Critical** — moving beyond simple occupancy counting by modeling spatial and temporal crowd interactions through a graph neural network pipeline.

> **Team:** Piyush Gupta (AI & Data Lead) · Aayushi Gupta (Pipeline & Frontend Lead)
> **Upstream:** Forked from [Piyushh-Gupta/CrowdDNA](https://github.com/Piyushh-Gupta/CrowdDNA) · MIT License

---

## Project Status

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Project scaffold & configuration | ✅ Complete |
| 2 | Video ingestion module | ✅ Complete |
| 3 | YOLOv8 pedestrian detection | ✅ Complete |
| 4 | Interaction graph construction (GAT) | ✅ Complete |
| 5 | Synthetic data generation & training pipeline | ✅ Complete |
| 6 | ByteTrack multi-object tracking | ✅ Complete |
| 7 | Pipeline orchestration (`CrowdFlowPipeline`) | ✅ Complete |
| 8 | Gradio UI | ✅ Complete |
| 9 | Final integration with real deployment model | ✅ Complete |
| 12C | Repository hardening | 🔄 In Progress |

---

## System Architecture

The pipeline follows a **pipe-and-filter** design: each stage has a single responsibility and communicates through stable, versioned contracts defined in `docs/INTEGRATION_CONTRACT.md`.

```mermaid
flowchart TD
    A["📹 Video Upload\n(MP4 / AVI)"]
    B["VideoIngestor\ncrowdflow_dna/ingestion/video_loader.py\nFrame sampling at rate N"]
    C["Yolov8Detector\ncrowdflow_dna/detection/detector.py\nYOLOv8n · class=person · conf≥0.35"]
    D["ByteTracker\ncrowdflow_dna/tracking/tracker.py\nPersistent track IDs + velocity estimation"]
    E["GraphBuilder\ncrowdflow_dna/graph/graph_builder.py\nSpatial proximity graph per frame\nNodes=tracks · Edges=proximity radius 2.0m"]
    F["SequenceBuffer\ncrowdflow_dna/inference/sequence_buffer.py\nSliding-window temporal batch assembly"]
    G["InferenceRuntime\ncrowdflow_dna/inference/runtime.py\nTorchScript or ONNX backend\nGAT+GRU forward pass"]
    H["Risk Classification\nSafe · Congesting · Critical"]
    I["FrameAnnotator\ncrowdflow_dna/rendering/video_renderer.py\nBounding boxes + risk labels overlaid"]
    J["TimelineBuilder\ncrowdflow_dna/rendering/timeline.py\nPer-frame prediction accumulation"]
    K["Gradio UI\napp.py\nAnnotated video · Risk timeline · Metadata"]

    A --> B --> C --> D --> E --> F --> G --> H
    H --> I --> K
    H --> J --> K
```

> The pipeline runs in **dummy mode** (structural output, no risk labels) when `CROWDDNA_MODEL_PATH` is unset, and **inference mode** when a valid `deployment.pt` or `deployment.onnx` is provided.

---

## Model Architecture

> The ML subsystem was designed and implemented by Piyush Gupta (AI & Data Lead). This section documents the architecture as defined in `ARCHITECTURE.md` and `docs/INTEGRATION_CONTRACT.md`.

### Data Generation
Synthetic crowd scenarios are generated using `pysocialforce` via `ScenarioFactory` → `SimulationRunner` → `AutoLabeler` → `DatasetSerializer`. The baseline dataset comprises **300 sequences × 300 timesteps**, with an average of **35 pedestrians and 193 edges per frame**.

### Model Components

| Component | Class | Description |
|-----------|-------|-------------|
| Graph encoder | `CrowdDNAGAT` | 2-layer Graph Attention Network; embeds pedestrian spatial interactions |
| Temporal encoder | `TemporalEncoder` | 2-layer GRU; captures crowd dynamics across the frame sequence |
| Classifier | `RiskClassifier` | MLP head; outputs logits for Safe / Congesting / Critical |
| Full model | `CrowdDNAModel` | Integrates GAT + GRU + MLP; ~422K parameters |

**Deployment flow:**
```
best.pt  →  training.validate_deployment  →  deployment.pt (TorchScript)
                                                     ↓
                                             InferenceRuntime
```

TorchScript inference latency (batch size 1, CPU): **~3.75 ms per sequence** (see `baseline_results.md`).

---

## Gradio Interface

> The Gradio UI and end-to-end pipeline orchestration were implemented by **Aayushi Gupta (Pipeline & Frontend Lead)**.

**Components implemented:**
- `CrowdFlowPipeline` (`crowdflow_dna/pipeline.py`) — orchestrates all pipeline stages end-to-end, owns the inference lifecycle
- `VideoIngestor` (`crowdflow_dna/ingestion/video_loader.py`) — frame decoding and sampling
- `Yolov8Detector` (`crowdflow_dna/detection/detector.py`) — per-frame pedestrian detection
- `ByteTracker` (`crowdflow_dna/tracking/tracker.py`) — track ID assignment and velocity estimation
- `FrameAnnotator` (`crowdflow_dna/rendering/video_renderer.py`) — bounding box and risk label overlay
- `TimelineBuilder` (`crowdflow_dna/rendering/timeline.py`) — per-frame prediction accumulation
- `app.py` — Gradio Blocks UI with model path resolution via `CROWDDNA_MODEL_PATH`

**UI layout:**

| Panel | Content |
|-------|---------|
| Input | MP4/AVI video upload widget |
| Output | Annotated video with per-track bounding boxes and risk labels |
| Risk Timeline | Per-frame table: Frame · Region ID · Risk Label · Confidence |
| Metadata | FPS, resolution, duration, sample rate |
| Status bar | Operating mode (inference or dummy), backend, model version |

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- PyTorch (CPU or CUDA — install separately before `requirements.txt`)

### 1. Clone

```bash
git clone https://github.com/aayushiii18/CrowdDNA.git
cd CrowdDNA
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 2. Install PyTorch

Install the appropriate PyTorch build for your hardware **before** installing other requirements:

```bash
# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

> `torch-geometric==2.5.0` is required for the GAT graph construction components.

---

## Running the App

### Dummy mode (no model — verifies pipeline structure)

```bash
python app.py
```

The UI status bar will confirm: *"Analysis complete (dummy mode — no risk model loaded)."*

### Inference mode (requires `deployment.pt`)

Generate or obtain `deployment.pt` per `docs/DEPLOYMENT_GUIDE.md`, then set the model path:

```bash
# Linux / macOS
CROWDDNA_MODEL_PATH=/path/to/deployment.pt python app.py

# Windows PowerShell
$env:CROWDDNA_MODEL_PATH = "C:\path\to\deployment.pt"
python app.py
```

The status bar will confirm the backend format and model version on successful load.

---

## Running Tests

```bash
pytest tests/ -v
```

The test suite covers ingestion, detection, tracking, graph construction, model components, the inference runtime, pipeline integration, and the Gradio app callback. See `tests/` for the full list (28 test modules).

---

## Repository Structure

```
CrowdDNA/
├── app.py                          # Gradio UI entry point (Pipeline & Frontend Lead)
├── crowdflow_dna/
│   ├── pipeline.py                 # CrowdFlowPipeline — end-to-end orchestrator
│   ├── schemas.py                  # Shared data contracts (TrackItem, RiskPrediction)
│   ├── config.py                   # Configuration loader
│   ├── downloader.py               # Model path resolver
│   ├── errors.py                   # Shared exception types
│   ├── detection/                  # YOLOv8 pedestrian detection
│   ├── tracking/                   # ByteTrack multi-object tracking
│   ├── graph/                      # Interaction graph construction (GraphBuilder)
│   ├── inference/                  # InferenceRuntime + SequenceBuffer
│   ├── model/                      # GAT, GRU, full CrowdDNAModel
│   ├── ingestion/                  # Video frame decoding
│   └── rendering/                  # FrameAnnotator, TimelineBuilder
├── configs/
│   ├── default.yaml                # Production config (detection, tracking, graph, model)
│   └── default_smoke.yaml          # Lightweight config for fast CI runs
├── training/                       # Simulation, training, evaluation, export scripts
├── experiments/                    # Experiment outputs and baseline runs
├── tests/                          # 28 test modules covering all pipeline components
├── docs/                           # INTEGRATION_CONTRACT.md, DEPLOYMENT_GUIDE.md, etc.
├── handoff/                        # Phase handoff artifacts and checksums
├── Dockerfile                      # Container build
├── requirements.txt                # Python dependencies
└── baseline_results.md             # Canonical baseline metrics (v1.0.0)
```

---

## Technical Stack

| Layer | Technology |
|-------|-----------|
| Object detection | YOLOv8n (`ultralytics==8.1.29`) · COCO person class |
| Multi-object tracking | ByteTrack (via `ultralytics`) |
| Graph neural network | PyTorch Geometric `torch-geometric==2.5.0` |
| Model architecture | GAT (2-layer) + GRU (2-layer) + MLP classifier |
| Inference runtime | TorchScript (`.pt`) and ONNX (`.onnx`) backends |
| Frontend | Gradio 4.25.0 |
| Data generation | PySocialForce |
| Testing | pytest |
| Containerization | Docker |

---

## Baseline Results (v1.0.0)

Evaluated on the synthetic dataset generated by `ScenarioFactory`. See `baseline_results.md` for the full configuration snapshot and reproducibility details.

| Metric | Value |
|--------|-------|
| Dataset sequences | 300 |
| Frames / graphs | 90,000 |
| Avg. nodes per frame | 35.0 |
| Avg. edges per frame | 193.5 |
| Model parameters | ~422K |
| TorchScript inference latency | ~3.75 ms (batch size 1, CPU) |
| Accuracy (synthetic test set) | 1.0 |
| Macro F1 (synthetic test set) | 1.0 |

> **Important:** These metrics are measured on synthetically generated data produced by the same `ScenarioFactory` pipeline used for training. Performance on real crowd footage has not been independently benchmarked and should not be assumed to match these figures.

---

## Limitations

- **Synthetic training data only.** The model was trained entirely on `pysocialforce`-generated crowd simulations. Generalization to real-world footage (varying lighting, occlusion, camera angles) is not validated.
- **Scene-level classification.** The current inference model produces a single scene-level risk prediction per sequence window, applied uniformly to all active tracks. Region-level localized risk is not yet implemented.
- **Fixed-sequence GRU input.** Short sequences are zero-padded without masking; model behavior on very short clips may be unreliable.
- **Model artifact required for inference.** `deployment.pt` is not committed to the repository and must be generated from the training pipeline or obtained separately.
- **CPU latency on Hugging Face Spaces.** Processing timeout is set to 180 seconds (`configs/default.yaml`) to accommodate CPU-only Spaces environments.

---

## Team Contributions

| Role | Person | Responsibilities |
|------|--------|-----------------|
| AI & Data Lead | Piyush Gupta | Model architecture (GAT, GRU), synthetic data generation, training pipeline, model export (`deployment.pt`), InferenceRuntime, SequenceBuffer, CI/CD |
| Pipeline & Frontend Lead | Aayushi Gupta | End-to-end pipeline orchestration (`CrowdFlowPipeline`), video ingestion, YOLOv8 detection integration, ByteTrack tracking integration, frame annotation, risk timeline, Gradio UI (`app.py`), environment configuration |

The boundary between subsystems is defined in `docs/INTEGRATION_CONTRACT.md`: the ML subsystem provides `deployment.pt` and the `InferenceRuntime` API; the application layer consumes them through `CrowdFlowPipeline` without modifying runtime internals.

---

## Upstream Attribution

This fork is based on [Piyushh-Gupta/CrowdDNA](https://github.com/Piyushh-Gupta/CrowdDNA), developed as a joint project. The upstream repository contains the canonical model training artifacts and ML subsystem. This fork reflects active development contributions from the Pipeline & Frontend Lead role.

**License:** MIT — see [LICENSE](LICENSE)

---

## Development Standards

This project follows structured AI-assisted development conventions documented in:
- [`AGENTS.md`](AGENTS.md) — agent workflow rules
- [`WORKFLOW.md`](WORKFLOW.md) — Git branching and PR strategy
- [`CODING_STANDARDS.md`](CODING_STANDARDS.md) — code style and review standards
- [`docs/INTEGRATION_CONTRACT.md`](docs/INTEGRATION_CONTRACT.md) — ML ↔ application boundary contracts
