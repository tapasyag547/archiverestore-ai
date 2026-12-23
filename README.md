# ArchiveRestore AI — Film & Photo Archive Restorer

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Optimized-EE4C2C.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Test%20Suite-50%20Tests-brightgreen.svg)](#test-suite--quality-assurance)
[![Hardware](https://img.shields.io/badge/Target-Intel%20i5--1340P%20%7C%2016GB%20RAM-lightgrey.svg)](#hardware-target--cpu-optimization)

**ArchiveRestore AI** is a modular, non-destructive deep learning restoration pipeline and interactive Streamlit application engineered for historical photographs, faded daguerreotypes, and scanned vintage film prints.

Designed around **historical authenticity over generative hallucination**, the system isolates and inpaints physical emulsion defects (scratches, dust specks, cracks, paper tears) while preserving unmasked pixels bitwise identically, maintaining native image dimensions, and giving archivists fine-grained control over optional face enhancement, super-resolution, and colorization stages.

---

## Problem Statement

Historical photographic archives and scanned vintage film prints degrade over time due to physical handling, emulsion cracking, dust accumulation, fading, and low-resolution digitization. Existing end-to-end generative restoration tools often suffer from three critical limitations for archival work:

1. **Destructive global processing**: Many tools re-synthesize the entire image, subtly altering undamaged textures, clothing, film grain, or subject identity.
2. **Opaque, forced model chaining**: Users cannot inspect, approve, or bypass individual restoration steps (such as face reconstruction or colorization).
3. **Heavy GPU hardware requirements**: Most modern pipelines assume high-VRAM discrete NVIDIA GPUs, making them inaccessible on standard consumer laptops or archival workstations.

---

## Objectives

- **Non-destructive physical defect repair**: Detect scratches, cracks, and dust automatically with mathematical morphology, allow manual pixel-level mask refinement, and guarantee 100% bitwise preservation of all unmasked pixels during deep inpainting.
- **Human-in-the-loop archival control**: Make every neural restoration stage independently executable, tunable, cancellable, and revertible, including per-face Accept/Reject approval for facial enhancement.
- **CPU-first memory-bounded execution**: Run all 5 stages smoothly on a consumer Intel CPU with 16 GB RAM by using sequential lazy loading, tiled inference with raised-cosine blending, and explicit RAM unloading (`unload()` + `gc.collect()`).
- **Transparent provenance & ethics**: Verify all pretrained model checkpoints via SHA-256 checksums and display clear AI-generation disclosures for generative stages (face restoration and colorization).

---

## Key Features

- **Stage 1 — Automated Defect Detection & Interactive Mask Canvas**:
  - Multi-scale directional morphological Top-Hat (light scratches), Black-Hat (dark cracks), and dust/spot detection with configurable sensitivity (`0.10`–`0.95`).
  - Interactive drawing canvas (`streamlit-drawable-canvas`) with **Add Defects (Red)** and **Erase Defects (Green)** modes, adjustable brush radius (`2`–`50 px`), **Viewport Zoom (`1.0x`–`4.0x`) & Pan** mapped back to full native resolution, and a 15-step **Undo/Redo** history stack.
- **Stage 2 — Deep Inpainting (LaMa)**:
  - Runs the `big-lama.pt` TorchScript model using Fast Fourier Convolutions (FFCs) with modulo-8 reflection padding and tiled execution (`768x768` tiles, `64 px` overlap, raised-cosine feathering).
  - Guarantees strict bitwise preservation of unmasked pixels (`mask == 0`) and supports cooperative mid-inference cancellation.
- **Stage 3 — Identity-Preserving Face Enhancement (CodeFormer)**:
  - Combines RetinaFace (`detection_Resnet50_Final.pth`), CodeFormer discrete codebook Transformer (`codeformer.pth`), and ParseNet (`parsing_parsenet.pth`) soft boundary blending.
  - Provides a per-face inspection panel showing the 512x512 input crop, enhanced face, reconstruction difference heatmap, fidelity slider ($w \in [0.50, 1.00]$), and independent **Accept / Reject** controls.
- **Stage 4 — High-Resolution Super-Resolution (Real-ESRGAN)**:
  - Pure PyTorch RRDBNet (`RealESRGAN_x2plus.pth` with native `pixel_unshuffle(scale=2)` and `RealESRGAN_x4plus.pth`) with tiled CPU execution (`384x384` tiles, `32 px` overlap) and cooperative cancellation.
  - Continuous bicubic blending slider ($\alpha \in [0.50, 1.00]$, default `0.85`) to retain natural film grain and prevent plastic over-smoothing.
- **Stage 5 — Historical Photograph Colorization (SIGGRAPH17 / ECCV16)**:
  - Pure PyTorch implementations of Zhang et al. `SIGGRAPH17` and `ECCV16` operating in CIELAB space so the native-resolution Lightness channel ($L^*$) is preserved while only chrominance ($a^*, b^*$) is predicted.
  - Continuous Chroma Saturation slider ($\beta \in [0.00, 1.00]$, default `0.65`) with exact bitwise monochrome bypass at $\beta = 0.00$.
- **Multi-Panel Inspection & Lossless Export**:
  - Side-by-side comparison viewer, difference heatmaps, overlay inspections, telemetry metrics (elapsed time, defect pixel counts, peak RAM), and lossless full-resolution PNG export.

---

## Technologies & Libraries Used

| Category | Technologies / Libraries |
| :--- | :--- |
| **Language** | Python 3.10 / 3.12 |
| **Deep Learning** | PyTorch (CPU-optimized), Torchvision, Pure-PyTorch RRDBNet, CodeFormer, RetinaFace, ParseNet, SIGGRAPH17 & ECCV16, LaMa (TorchScript) |
| **Computer Vision & Scientific Computing** | OpenCV (`opencv-python-headless`), NumPy, SciPy, scikit-image, Pillow, Matplotlib |
| **Web Application & Interactive UI** | Streamlit, `streamlit-drawable-canvas`, `streamlit-image-comparison` |
| **Configuration & Telemetry** | PyYAML, `psutil`, `requests`, `tqdm`, `gdown` |
| **Testing & QA** | `pytest` (50 unit, edge-case, and end-to-end tests) |

---

## System Architecture

The restoration pipeline is structured into five modular, independently executable stages. No model chaining is forced; each stage can be executed, tuned, reverted, or bypassed independently, and downstream state automatically invalidates when an upstream stage is modified.

```mermaid
flowchart TD
    A["Raw Historical Photograph (Upload or Sample)"] --> B["Stage 1: Automated Defect Detection & Interactive Masking"]
    B --> C["Stage 2: LaMa Deep Inpainting (Fast Fourier Convolutions)"]
    C --> D{"Optional: Enhance Faces?"}
    D -- Yes --> E["Stage 3: CodeFormer Face Restoration (RetinaFace + ParseNet)"]
    D -- No / Skip --> F{"Optional: Super-Resolution?"}
    E --> F
    F -- Yes (2x / 4x) --> G["Stage 4: Real-ESRGAN Super-Resolution (RRDBNet + Blending)"]
    F -- No / Skip --> H{"Optional: Colorize Photo?"}
    G --> H
    H -- Yes (SIGGRAPH17 / ECCV16) --> I["Stage 5: CIELAB Colorization (Luminance Locked)"]
    H -- No / Skip --> J["Multi-Panel Comparison & Lossless PNG Export"]
    I --> J
```

### Hardware Target & CPU Optimization

ArchiveRestore AI is engineered to run on standard laptops and workstations without a discrete GPU:

- **Reference Hardware**: Intel Core i5-1340P (12 Cores / 16 Threads), 16 GB RAM (Windows 11 / Linux)
- **Peak RAM Ceiling**: $\le 800\text{ MB}$ working process RSS across the full 5-stage pipeline
- **Memory Management**: Every neural engine inherits from `BaseRestorationEngine` (`src/core/base_engine.py`) and uses sequential lazy loading plus explicit `unload()` + `gc.collect()` routines (also exposed as UI buttons) to free RAM immediately after inference.

---

## Project Directory Structure

```text
ArchiveRestoreAI/
├── app/
│   ├── app.py                              # Main Streamlit 5-stage restoration dashboard
│   └── components/
│       ├── comparison_viewer.py            # Multi-panel comparison tabs, metrics & PNG exports
│       ├── mask_editor.py                  # Interactive drawable canvas with zoom/pan mapping
│       └── sidebar.py                      # Image upload, sample picker & detection controls
├── configs/
│   ├── models_config.yaml                  # Model checkpoint URLs, sizes & license metadata
│   └── pipeline_config.yaml                # Default CPU threads, thresholds & stage parameters
├── data/
│   ├── datasets/                           # Dataset CSV manifests (4K scans git-ignored)
│   ├── outputs/                            # Local exports & inspection outputs (git-ignored)
│   ├── samples/                            # Bundled real-world vintage sample photographs
│   └── synthetic/                          # Synthetic evaluation directory (git-ignored)
├── docs/
│   └── screenshots/                        # Application UI screenshots for documentation
├── scripts/
│   ├── download_weights.py                 # Unified CLI to check & download model weights
│   ├── download_lama_checkpoint.py         # LaMa checkpoint downloader
│   ├── download_codeformer_checkpoints.py  # CodeFormer, RetinaFace & ParseNet downloader
│   ├── download_realesrgan_checkpoints.py  # Real-ESRGAN 2x & 4x downloader
│   ├── download_colorizer_checkpoints.py   # SIGGRAPH17 & ECCV16 downloader
│   ├── download_full_real_dataset.py       # Figshare 4K film damage dataset downloader
│   ├── validate_environment.py             # Environment & dependency validation script
│   └── verify_final_qa_workflow.py         # End-to-end 5-stage QA verification script
├── src/
│   ├── core/
│   │   ├── base_engine.py                  # Abstract engine lifecycle, timing & RAM tracking
│   │   ├── defect_detector.py              # Multi-scale morphological scratch/dust detector
│   │   ├── inpainter.py                    # LaMa FFC tiled inpainting engine
│   │   ├── face_restorer.py                # CodeFormer + RetinaFace + ParseNet engine
│   │   ├── upscaler.py                     # Real-ESRGAN 2x / 4x tiled upscaling engine
│   │   ├── colorization_engine.py          # CIELAB historical colorization engine
│   │   ├── codeformer/                     # Pure PyTorch CodeFormer, VQGAN, RetinaFace & ParseNet
│   │   ├── colorizer/                      # Pure PyTorch SIGGRAPH17 & ECCV16 architectures
│   │   └── realesrgan/                     # Pure PyTorch RRDBNet architecture
│   └── utils/
│       ├── compatibility.py                # CPU threading & Streamlit/Torchvision shims
│       ├── dataset_loader.py               # Dataset discovery, pair loading & CSV export
│       └── model_downloader.py             # SHA-256 verified checkpoint download manager
├── tests/                                  # 50 unit, edge-case & integration tests
├── weights/                                # Local model weights (git-ignored; manifests tracked)
├── ARCHITECTURAL_SPECIFICATION.md          # Detailed system design specification
├── DATASET_CATALOG.md                      # Dataset registry & provenance catalog
├── requirements.txt                        # Core Python dependencies
├── requirements_optional.txt               # Optional dependencies
└── README.md                               # Project documentation
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/tapasyag547/archiverestore-ai.git
cd archiverestore-ai
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Optional: verify environment setup with `python scripts/validate_environment.py`.)*

### 4. Download Model Checkpoints

Pretrained weights are excluded from Git due to file size (~1.1 GB total). Check current weight status or download the required checkpoints using the provided scripts:

```bash
# Check status of local checkpoints
python scripts/download_weights.py --status

# Download checkpoints by stage
python scripts/download_lama_checkpoint.py
python scripts/download_codeformer_checkpoints.py
python scripts/download_realesrgan_checkpoints.py
python scripts/download_colorizer_checkpoints.py
```

#### Model Weights & Checkpoint Provenance

| Model / Sub-Model | Checkpoint Filename | Size (Bytes) | SHA-256 Checksum | Code License | Checkpoint Terms |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LaMa** (Inpainting) | `big-lama.pt` | 206,944,989 | `525c34cb2c4811a2f646067b55502fc8094676be326f5ff4e963cefe9db50a04` | Apache 2.0 | Places2 Research / Non-Commercial |
| **CodeFormer** (Face) | `codeformer.pth` | 378,609,767 | `c9735d4d46e495204128ab6ecaa00c28ec23956ca93e62054c2598380d603e5c` | S-Lab 1.0 | Non-Commercial Research Only |
| **RetinaFace** (Detection) | `detection_Resnet50_Final.pth` | 109,600,859 | `0148da39b5b292c695a43878b1735cf04b1ea82c0b58e727e4eb13ff954ee21e` | MIT | Academic Research Distribution |
| **ParseNet** (Face Parsing) | `parsing_parsenet.pth` | 85,607,419 | `86383a8b44ff9841f38e6ea477f1b95ff1a9c3701fd63901b0f51ccab5ce5c24` | MIT | Academic Research Distribution |
| **Real-ESRGAN 2x** | `RealESRGAN_x2plus.pth` | 67,021,249 | `47e1635391e4ab61d3685f4035661a4f08e48ffae9c91d90479cb4527953ea3e` | BSD 3-Clause | BSD 3-Clause (Permissive) |
| **Real-ESRGAN 4x** | `RealESRGAN_x4plus.pth` | 67,021,173 | `466ab7a8848be464f1418702f3cc4fb9ab5fe93f66c0d8b4dc5cfb6635293290` | BSD 3-Clause | BSD 3-Clause (Permissive) |
| **SIGGRAPH17** (Color) | `siggraph17-df00044c.pth` | 136,787,426 | `df00044c0a4d7c3edcecf6f75437ce346a66e7a42612d9b968e1a7e17dbc6f66` | BSD 2-Clause | Academic / Non-Commercial (ImageNet) |
| **ECCV16** (Color) | `colorization_release_v2-9b330a0b.pth` | 128,976,165 | `9b330a0bae53f4ded77b1e23defbf78beaa09c10ebc4c4999e8e4f4a160b93f9` | BSD 2-Clause | Academic / Non-Commercial (ImageNet) |

---

## Running the Application

Launch the interactive Streamlit restoration dashboard:

```bash
streamlit run app/app.py
```

Open your browser to `http://localhost:8501`. You can upload your own photograph (JPG, PNG, TIFF) or select one of the bundled vintage samples from the sidebar.

---

## Screenshots

### Interactive Dashboard — Defect Masking, LaMa Inpainting & Side-by-Side Comparison
![ArchiveRestore AI Inpainting Dashboard](docs/screenshots/ui_inpainting_dashboard.png)

### Real-ESRGAN Super-Resolution & CIELAB Historical Colorization Controls
![ArchiveRestore AI Super-Resolution and Colorization](docs/screenshots/ui_upscaling_colorization.png)

---

## Empirical Benchmark & Performance Evaluation

Evaluated on authentic vintage photographs (`vintage_family_scratched.png`, $298 \times 450$) and high-resolution test scans on an **Intel Core i5-1340P CPU** (16 GB RAM, 8 PyTorch threads):

| Stage | Operation | Execution Time | Peak Memory RSS | Output Dimensions / Parity |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | Defect Detection (Morphology) | 0.21 s | 215 MB | $298 \times 450$ (Exact) |
| **Stage 2** | LaMa Deep Inpainting | 7.32 s | 639 MB | $298 \times 450$ (100% unmasked bitwise parity) |
| **Stage 3** | CodeFormer Face Restoration | 2.70 s | 460 MB | $298 \times 450$ (Exact) |
| **Stage 4** | Real-ESRGAN 2x Super-Resolution | 13.24 s | 534 MB | $596 \times 900$ (Exact 2x, aspect locked) |
| **Stage 5** | SIGGRAPH17 Colorization ($\beta = 0.65$) | 6.57 s | 707 MB | $596 \times 900$ (Luminance MAE = 0.109 levels) |
| **Total** | **Full 5-Stage Sequential Pipeline** | **30.04 s** | **707 MB** | **Bounded RAM (< 800 MB)** |

For a $1024 \times 1024$ scan upscaled $2\times$ to $2048 \times 2048$ (`384x384` tiles, `32 px` overlap), process memory peaked at **787.4 MB** and dropped to **695.5 MB** immediately upon calling `unload()`.

---

## Test Suite & Quality Assurance

The repository includes 50 automated tests covering defect detection, interactive canvas coordinate mapping, LaMa bitwise unmasked parity, CodeFormer edge cases, Real-ESRGAN tiling/aspect ratio, CIELAB colorization monotonicity, cooperative cancellation, and dataset loading:

```bash
python -m pytest tests/ -v
```

---

## Current Implementation Status

- [x] **Stage 1**: Multi-scale morphological defect detection (`DefectDetector`) and interactive canvas mask editor with zoom, pan, brush sizing, and 15-step undo/redo.
- [x] **Stage 2**: Tiled LaMa Fast Fourier Convolution inpainting (`LaMaInpainter`) with strict bitwise unmasked preservation and cooperative cancellation.
- [x] **Stage 3**: Optional CodeFormer + RetinaFace + ParseNet face restoration (`CodeFormerRestorer`) with per-face difference heatmaps and Accept/Reject compositing.
- [x] **Stage 4**: Optional Real-ESRGAN 2x & 4x tiled super-resolution (`RealESRGANUpscaler`) with bicubic texture blending ($\alpha$) and cancellation.
- [x] **Stage 5**: Optional SIGGRAPH17 & ECCV16 CIELAB colorization (`HistoricalColorizer`) with luminance locking and chroma saturation ($\beta$) control.
- [x] **Inspection & Export**: Multi-panel comparison viewer, telemetry banners, RAM unload controls, and lossless full-resolution PNG export.
- [x] **Verification**: 50 automated `pytest` tests and end-to-end stage permutation verification scripts.

---

## Future Enhancements

- **Batch / Archive Folder Processing**: CLI and UI queue support to restore entire folders of scanned film strips with shared mask/parameter presets.
- **Optional GPU Acceleration**: Automatic CUDA / MPS / DirectML device selection when compatible accelerators are available, while preserving CPU-first fallback.
- **Video & Motion Picture Film Support**: Temporal consistency extensions for restoring frame sequences from digitized 8mm/16mm/35mm motion picture reels.
- **Archival Metadata Preservation**: Retaining EXIF/IPTC/XMP archival metadata and embedding non-destructive restoration audit logs into exported PNG/TIFF headers.
- **Additional Film Grain & Tone Controls**: Optional calibrated silver-halide grain matching and subtle local contrast (CLAHE) controls.

---

## Ethical AI Disclosure & Archival Limitations

> [!WARNING]
> **Archival and Historical Disclosure**
>
> 1. **No Claim of Archival Truth**: Restored photographs produced by this system represent **probabilistic visual reconstructions**, not authentic historical documents.
> 2. **Colorization Provenance**: Colors predicted by SIGGRAPH17 and ECCV16 are statistical estimations derived from ImageNet priors and do not reflect verified historical pigments, fabrics, or eye colors.
> 3. **Facial Identity Preservation**: CodeFormer uses a generative facial codebook prior. Users should inspect per-face difference heatmaps and use high fidelity weights ($w \ge 0.75$) or reject individual faces whenever authenticity is prioritized.
> 4. **Conservation Practice**: Never overwrite or discard original archival master scans; always label AI-restored outputs as derivative works.

---

## Acknowledgments

- **LaMa**: Roman Suvorov et al. (Samsung AI Center)
- **CodeFormer**: Shangchen Zhou, Chongyi Li, Chen Change Loy (S-Lab, NTU)
- **Real-ESRGAN**: Xintao Wang, Liangbin Xie, Chao Dong, Ying Shan (Tencent ARC Lab)
- **Colorful Image Colorization (ECCV16 / SIGGRAPH17)**: Richard Zhang, Phillip Isola, Alexei A. Efros (UC Berkeley)
- **Film Damage Restoration Benchmark**: Daniela Ivanova, John Williamson, Paul Henderson (Eurographics 2023)
