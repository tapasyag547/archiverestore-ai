# ArchiveRestore AI — System Architecture & Engineering Specification (Revised v2.0)

## 1. Executive Summary & Core Engineering Philosophy

**ArchiveRestore AI** is a modular deep learning application designed to restore damaged, faded, scratched, and degraded historical photographs and archival film scans.

### Guiding Principles
1. **User Agency & Non-Destructive Restoration**: Automated AI models must never force changes onto the user. Every restoration stage (scratch inpainting, face restoration, enhancement, upscaling, colorization) is fully toggleable. The user has inspect-and-correct control over damage masks and can reject face modifications that do not preserve identity.
2. **Modular Independence**: Each restoration engine is an isolated component capable of operating standalone. If a photograph only needs scratch removal without upscaling or colorization, only the scratch module runs.
3. **Empirical Evaluation over Assumptions**: Metric targets (PSNR, SSIM, LPIPS, NIQE) and hardware RAM footprints are treated as empirical hypotheses to be systematically measured on the target system (Intel Core i5-1340P, 16 GB RAM), rather than guaranteed constants.
4. **License Transparency**: Full clarity regarding open-source and academic/research licensing of all models and checkpoints.
5. **Image-First Focus**: Complete focus on high-quality still photograph and film scan restoration; video restoration is deferred.

---

## 2. Revised High-Level System Architecture

```mermaid
flowchart TD
    subgraph UI ["Presentation Layer (Streamlit)"]
        UI_Upload["Upload Image (TIFF/PNG/JPEG)"]
        UI_MaskEditor["Interactive Mask Inspector & Canvas Brush (Add/Erase)"]
        UI_StageToggles["Stage Selector: [x] Inpaint [ ] Face [ ] Upscale [ ] Colorize"]
        UI_FaceReject["Face Inspector: Accept Restored Face vs. Retain Original"]
        UI_Comparison["Multi-Mode Comparison Slider (Split / Side-by-Side / Diff)"]
        UI_Telemetry["Live System Telemetry (RAM MB, Execution Time ms)"]
        UI_Metrics["Evaluation Dashboard (PSNR, SSIM, LPIPS, NIQE)"]
    end

    subgraph PipelineMgr ["Modular Pipeline Controller & Telemetry"]
        Orch["Selective Pipeline Orchestrator"]
        Profiler["Real-Time Resource Profiler (psutil + time)"]
        MemMgr["Dynamic Lifecycle Manager (Load -> Process -> Purge -> gc.collect)"]
        Fallbacks["Safety Fallbacks (Auto-Tile, RAM Throttling)"]
    end

    subgraph CoreEngines ["Independent Restoration Engines"]
        E_Det["1. Hybrid Defect Detector (OpenCV Morphological + Top-Hat + User Edits)"]
        E_Inp["2. Inpainting Engine (LaMa / FFC)"]
        E_Face["3. Optional Face Restorer (CodeFormer w in [0, 1] + Rejection Logic)"]
        E_SR["4. Super-Resolution & Enhancement (Real-ESRGAN with Dynamic Tiling)"]
        E_Color["5. Optional Colorization (DeOldify NoGAN in CIE-Lab)"]
    end

    subgraph EvalModule ["Empirical Evaluation Suite"]
        Eval_Ref["Full-Reference (PSNR, SSIM, LPIPS on Synthetic Benchmarks)"]
        Eval_NoRef["No-Reference Indicators (NIQE, BRISQUE on Real Archives)"]
        Eval_Face["Identity Verification (Crop Diff & Feature Similarity)"]
    end

    UI_Upload --> Orch
    UI_StageToggles --> Orch
    Orch --> Profiler
    Profiler --> MemMgr
    
    Orch --> E_Det
    E_Det --> UI_MaskEditor
    UI_MaskEditor --> E_Inp
    E_Inp --> E_Face
    E_Face --> UI_FaceReject
    UI_FaceReject --> E_SR
    E_SR --> E_Color
    
    E_Color --> UI_Comparison
    Orch --> EvalModule
    EvalModule --> UI_Metrics
    Profiler --> UI_Telemetry
```

---

## 3. Project Folder Structure

```text
ArchiveRestoreAI/
├── configs/
│   ├── pipeline_config.yaml      # Default thresholds, tile sizes, fidelity sliders
│   └── models_config.yaml        # Model checkpoint URLs, SHA-256 hashes, licenses
├── data/
│   ├── samples/                  # Real-world vintage test photographs (unpaired)
│   ├── synthetic/                # Synthetic degraded/clean image pairs for objective scoring
│   │   ├── clean/
│   │   └── degraded/
│   └── outputs/                  # Exported restored images and comparison logs
├── weights/                      # Local storage for verified model checkpoints
│   ├── lama/                     # big-lama.pt
│   ├── codeformer/               # codeformer.pth, facelib checkpoints
│   ├── realesrgan/               # RealESRGAN_x4plus.pth, RealESRNet_x4plus.pth
│   └── deoldify/                 # Optional: ColorizeArtistic_gen.pth
├── src/
│   ├── core/                     # Modular, independently testable engines
│   │   ├── __init__.py
│   │   ├── base_engine.py        # Abstract base class with lifecycle & telemetry
│   │   ├── defect_detector.py    # Hybrid damage detector (OpenCV top-hat, black-hat, contours)
│   │   ├── inpainter.py          # LaMa inpainting engine
│   │   ├── face_restorer.py      # CodeFormer engine with fidelity slider and face alignment
│   │   ├── upscaler.py           # Real-ESRGAN engine with dynamic CPU tiling
│   │   └── colorizer.py          # Optional DeOldify engine (isolated from core dependencies)
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── orchestrator.py       # Selective execution graph (enables/disables any stage)
│   │   └── memory_manager.py     # Process memory monitoring and garbage collection
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── reference_metrics.py  # PSNR, SSIM, LPIPS calculation
│   │   ├── no_reference_metrics.py# NIQE, BRISQUE calculation
│   │   └── face_evaluator.py     # Face similarity and pixel-difference comparator
│   └── utils/
│       ├── __init__.py
│       ├── compatibility.py      # BasicSR / torchvision runtime shims
│       ├── image_ops.py          # Color space transforms, padding, cropping
│       ├── profiler.py           # Execution time and RAM tracking (psutil)
│       └── model_downloader.py   # Checksum-verified model weight downloader
├── app/                          # Streamlit User Interface
│   ├── __init__.py
│   ├── app.py                    # Main UI entry point
│   └── components/
│       ├── sidebar.py            # Stage checkboxes, hardware telemetry, sliders
│       ├── mask_editor.py        # Interactive inspection and canvas editing of damage mask
│       ├── face_inspector.py     # Side-by-side face inspector with Accept/Reject buttons
│       ├── comparison_viewer.py  # Interactive before/after split slider
│       └── metrics_panel.py      # Empirical metrics display
├── colab/
│   ├── ArchiveRestore_Colab_Backend.ipynb # Optional GPU runtime for large batches
│   └── colab_bridge.py           # API bridge for remote GPU execution
├── tests/
│   ├── test_defect_detector.py   # Unit test for automatic mask generation
│   ├── test_inpainter.py         # Unit test for LaMa inpainting
│   ├── test_face_restorer.py     # Unit test for CodeFormer and fidelity range
│   ├── test_upscaler.py          # Unit test for Real-ESRGAN CPU tiling
│   ├── test_colorizer.py         # Unit test for DeOldify isolation
│   ├── test_selective_pipeline.py# Unit test verifying arbitrary stage combinations
│   └── test_memory_profiler.py   # Unit test verifying RAM release after model purge
├── scripts/
│   ├── validate_environment.py   # Step 0 pre-flight dependency and hardware check
│   ├── download_weights.py       # Selective model downloader
│   └── run_benchmark.py          # Batch evaluation script outputting CSV metrics
├── requirements.txt              # Pinned core requirements
├── requirements_optional.txt     # Optional modules (e.g. DeOldify/fastai)
├── README.md
└── ARCHITECTURAL_SPECIFICATION.md
```

---

## 4. Key Improvements & Deep Technical Details

### 4.1 Hybrid Scratch & Damage Detection (Inspect & Correct)

Relying exclusively on fixed Laplacian/Hessian kernels leads to missed irregular stains or false positives on fine fabric textures. ArchiveRestore AI implements a **4-step hybrid pipeline**:

```mermaid
flowchart LR
    A["Raw Grayscale / Scanned Input"] --> B["Multi-Scale Top-Hat & Black-Hat Transforms"]
    B --> C["Adaptive Bilateral Filtering & Dynamic Thresholding"]
    C --> D["Morphological Contour Filtering (Aspect Ratio & Area)"]
    D --> E["Generated Binary Mask"]
    E --> F["Streamlit Interactive Canvas (User Inspect, Draw, Erase)"]
    F --> G["Final Validated Mask for LaMa"]
```

1. **Morphological Top-Hat & Black-Hat Transforms**:
   - White scratches on dark backgrounds: $T_{hat}(I) = I - (I \circ K)$ (reveals bright thin structures).
   - Dark cracks and mold on light backgrounds: $B_{hat}(I) = (I \bullet K) - I$ (reveals dark thin structures).
   - Uses multi-scale linear and elliptical structuring elements $K$ at varying angles ($0^\circ, 45^\circ, 90^\circ, 135^\circ$).
2. **Adaptive Bilateral Filtering**: Preserves high-frequency photo edges (eye contours, clothing borders) while isolating sharp discontinuity cracks.
3. **Contour Geometry Filtering**: Small noise specks ($area < \theta_{min}$) or large structural objects are filtered out based on eccentricity and aspect ratio.
4. **Interactive User Inspection & Correction**:
   - The generated binary mask is rendered over the photograph as a semi-transparent red overlay in the Streamlit UI.
   - The user can adjust sensitivity thresholds in real time.
   - Using `streamlit-drawable-canvas`, the user can **paint missing defects** with a brush or **erase false positives** before the mask is passed to LaMa.
   - If the user prefers, they can bypass auto-detection and paint the mask manually from scratch.

---

### 4.2 Facial Identity Preservation & Explicit User Rejection

Restoring faces in archival photographs carries a significant risk of "identity drift" (altering bone structure, age, expression, or ethnic features). ArchiveRestore AI establishes strict guardrails:

1. **Fully Optional Stage**: Face restoration is disabled by default or toggled via an explicit UI checkbox `[ ] Enable Face Restoration`. If unchecked, the image passes directly from inpainting to enhancement/upscaling.
2. **Configurable CodeFormer Fidelity ($w$)**:
   - CodeFormer fuses the input feature map $\mathcal{F}_{in}$ and the codebook prior $\mathcal{Z}_{prior}$ via:
     $$\mathcal{F}_{fused} = w \cdot \mathcal{F}_{in} + (1 - w) \cdot \mathcal{Z}_{prior}, \quad w \in [0.0, 1.0]$$
   - $w$ is exposed to the user as a continuous slider (default $w = 0.75$).
   - We make **no claim** that any specific $w$ value universally guarantees identity preservation; the optimal balance depends on the degree of original degradation.
3. **Face Comparison & Rejection Mechanism**:
   - When face restoration is executed, the UI displays an **Isolated Face Inspection Panel** showing:
     - The original cropped face.
     - The restored cropped face.
     - A pixel-wise absolute difference heatmap ($|I_{orig} - I_{restored}|$) highlighting modified regions.
   - The user is presented with two explicit actions:
     - **[ Accept Restored Face ]**: Blends the restored face into the image using feathered Gaussian alpha masking.
     - **[ Reject & Keep Original Face ]**: Discards the CodeFormer output completely and retains the authentic face from the previous stage.
4. **Independent Face-Only Testing**: Face restoration can be tested on standalone cropped portrait images without running any other stage.

---

### 4.3 Modular Independence & Selective Stage Chaining

Photographs exhibit different degradation profiles. Chaining all models blindly often degrades image quality (e.g., passing a clean photograph through inpainting can cause slight blurring, or forcing colorization on a toned photograph can ruin historical sepia).

Every engine inherits from an abstract base class `BaseEngine` and supports independent execution:

| Stage Engine | Primary Role | When to Enable | When to Disable |
| :--- | :--- | :--- | :--- |
| **1. Defect Detector** | Binary mask generation | Physical cracks, dust, folds, stains present | Photo has no physical cracks (e.g. only blurry or faded) |
| **2. Inpainting (LaMa)** | Structural reconstruction | Defect mask has valid positive pixels | Mask is empty or no structural damage exists |
| **3. Face Restorer (CodeFormer)** | Facial detail reconstruction | Portrait photos with blurry/degraded faces | Non-portrait photos (landscapes, objects) or when original face must remain unaltered |
| **4. Super-Resolution (Real-ESRGAN)** | 2x/4x upscaling & sharpness | Low-resolution scans needing magnification or print readiness | User wants original pixel resolution preserved |
| **5. Colorization (DeOldify)** | Black-and-white color synthesis | Monochrome or heavily faded B&W photos | Original color photos, authentic sepia/cyanotype prints |

- The UI features a **Stage Execution Matrix** where any combination (e.g., *Inpainting Only*, *Upscaling Only*, or *Inpainting + Upscaling without Face Alteration*) can be executed.
- Each engine is accompanied by an independent unit test (`tests/test_*.py`) verifying its input/output contract in isolation.

---

### 4.4 Empirical Evaluation Methodology (No Fixed Score Guarantees)

Restoration quality varies across photograph types, degradation severity, and film grain. We do not guarantee fixed metric numbers prior to empirical testing.

#### 1. Synthetic Paired Benchmarks (Full-Reference)
- **Synthetic Dataset**: Pairs of clean high-resolution reference images ($I_{ref}$) and programmatically degraded inputs ($I_{deg}$) with known scratch masks, Gaussian noise, and blur kernels.
- **Metrics Calculated**:
  - **PSNR (Peak Signal-to-Noise Ratio)**:
    $$\text{PSNR} = 10 \cdot \log_{10}\left(\frac{\text{MAX}^2}{\text{MSE}(I_{ref}, I_{restored})}\right)$$
  - **SSIM (Structural Similarity Index)**: Evaluates luminance, contrast, and structural preservation.
  - **LPIPS (Learned Perceptual Image Patch Similarity)**: Measures perceptual distance in deep feature space (AlexNet backbone).
- **Reporting**: Displayed as empirical means and standard deviations across the benchmark test set.

#### 2. Real Archival Photographs (No-Reference Indicators)
- For historical scans with no ground truth:
  - **NIQE (Natural Image Quality Evaluator)**: Measures deviation from natural scene statistics. Lower scores generally indicate more natural image statistics.
  - **BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)**: Supplementary indicator of spatial quality.
- **Caveat**: No-reference metrics are used as **supplementary indicators**, not absolute ground truth, as they can occasionally favor over-sharpened images. Subjective visual side-by-side inspection remains primary.

---

### 4.5 Hardware Telemetry & Dynamic Memory Optimization

The host system has:
- **CPU**: Intel Core i5-1340P (13th Gen, 12 cores, 16 threads).
- **RAM**: 16 GB.
- **GPU**: Intel Iris Xe integrated graphics (no NVIDIA GPU / CUDA).

#### Dynamic Resource Monitoring (No Fixed RAM Assumptions)
Instead of assuming memory usage will remain below an arbitrary threshold (e.g. 3.5 GB), the system actively tracks and manages memory:
1. **Real-Time Telemetry via `psutil`**:
   - The application logs process resident set size (RSS) RAM before, during, and after each stage.
   - Live telemetry is displayed in the Streamlit sidebar: `Current RAM Usage: X.XX GB / 16.0 GB | Stage Elapsed: Y.Y s`.
2. **Dynamic RAM Safeguards & Throttling**:
   - Before executing a stage, the system inspects available system memory.
   - If available RAM falls below $3.0\text{ GB}$, the system triggers an emergency garbage collection sweep and logs a warning.
   - For images exceeding $2000\text{ px}$ on the long edge, the upscaler dynamically switches from whole-image processing to smaller tile chunks (`tile=256` or `tile=400`) to prevent out-of-memory errors.
3. **Strict Model Lifecycle Management**:
   ```python
   # Sequential Lifecycle in src/pipeline/memory_manager.py
   class ModelScope:
       def __init__(self, engine_factory):
           self.engine_factory = engine_factory
           self.engine = None
       def __enter__(self):
           self.engine = self.engine_factory()
           return self.engine
       def __exit__(self, exc_type, exc_val, exc_tb):
           del self.engine
           self.engine = None
           gc.collect()
           if torch.cuda.is_available():
               torch.cuda.empty_cache()
   ```

---

### 4.6 Dependency Validation Strategy & DeOldify Isolation

A critical point of failure in deep learning projects is library version conflict. We implement a **phased validation strategy**:

```mermaid
flowchart TD
    Step0["Run scripts/validate_environment.py"] --> TestTorch["1. Check Python 3.10 + PyTorch CPU + torchvision"]
    TestTorch --> TestBasicSR["2. Test BasicSR + torchvision monkey-patch"]
    TestBasicSR --> TestCore["3. Test facexlib + CodeFormer + Real-ESRGAN imports"]
    TestCore --> CoreOK{"Core Dependencies Pass?"}
    CoreOK -- No --> FixCore["Resolve Core Conflict before proceeding"]
    CoreOK -- Yes --> CheckDeOldify["4. Test DeOldify / fastai requirements"]
    CheckDeOldify --> DeOldifyOK{"DeOldify Compatible?"}
    DeOldifyOK -- Yes --> IncludeDeOldify["Enable Colorization in Pipeline"]
    DeOldifyOK -- No --> IsolateDeOldify["Treat Colorization as Optional Add-on; Proceed with Core Restoration"]
```

1. **Step 0 Pre-Flight Script (`scripts/validate_environment.py`)**:
   - Runs before any model checkpoints are downloaded.
   - Validates Python version ($3.10$), imports `torch`, `torchvision`, `cv2`, `PIL`, `numpy`.
   - Tests the `torchvision.transforms.functional_tensor` compatibility shim for `basicsr`.
   - Instantiates dummy forward passes through mock inputs to ensure no missing DLLs or C++ runtime errors exist on Windows.
2. **DeOldify Isolation Strategy**:
   - DeOldify depends on `fastai v1` or specific PyTorch variants that can introduce dependency friction with modern PyTorch releases.
   - **Architecture Decision**: DeOldify is isolated in `src/core/colorizer.py` with dynamic import handling (`try / except ImportError`).
   - Core restoration (inpainting, face restoration, upscaling, evaluation) operates completely independently of DeOldify.
   - If DeOldify dependencies conflict with the primary environment, the application marks colorization as disabled while keeping all other restoration features 100% operational.

---

### 4.7 Video Restoration Scope Clarification

In accordance with project scope and quality priorities:
- **Video restoration is explicitly excluded from the initial implementation.**
- Vintage video restoration introduces temporal flicker, frame-to-frame identity jitter, optical flow estimation, and severe CPU compute bottlenecks that would compromise the quality of the core application.
- The entire system architecture, pipeline, and evaluation are focused exclusively on **achieving the highest possible quality for archival photographs and scanned film prints.**

---

### 4.8 Pretrained Model Licensing & Permitted Uses

| Model / Library | Primary Repository | Code License | Checkpoint / Weight License | Permitted Project Use | Notes for Academic / End-Term Submission |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LaMa** | `advimman/lama` (Samsung Research) | Apache 2.0 | Trained on Places2 (Research/Non-Commercial) | Permitted for academic / non-commercial project | Full attribution required; Apache 2.0 allows academic evaluation. |
| **CodeFormer** | `sczhou/CodeFormer` (S-Lab, NTU) | S-Lab License 1.0 | Non-Commercial Research Only | Permitted for academic / non-commercial project | Explicitly permits non-commercial academic research and educational evaluation. |
| **Real-ESRGAN** | `xinntao/Real-ESRGAN` (ARC Lab, Tencent) | BSD 3-Clause | BSD 3-Clause | Permitted (Permissive Open Source) | Fully open source; commercial and academic use permitted with notice. |
| **DeOldify** | `jantic/DeOldify` | MIT License | MIT / Creative Commons (Research) | Permitted for academic / non-commercial project | Permissive code license; research weights permitted. |
| **RetinaFace / FaceXLib** | `yakhyo/face-reidentification` / `xinntao/facexlib` | MIT License | MIT / Academic | Permitted | Standard face detector used by CodeFormer. |
| **LPIPS** | `richzhang/PerceptualSimilarity` | BSD 2-Clause | BSD 2-Clause | Permitted | Standard academic perceptual distance evaluation metric. |
| **Streamlit** | `streamlit/streamlit` | Apache 2.0 | N/A (UI Framework) | Permitted | Permissive open-source framework. |
| **OpenCV** | `opencv/opencv` | Apache 2.0 | N/A (CV Library) | Permitted | Permissive open-source library. |

---

## 5. Development Roadmap (Updated)

- **Phase 1: Environment & Validation**: Project structure, configurations, dependency pre-flight validation script, BasicSR shim, and selective model weight downloader.
- **Phase 2: Core Engines & Unit Tests**: Hybrid defect detector, LaMa inpainting, CodeFormer with fidelity slider and face alignment, Real-ESRGAN with dynamic CPU tiling, and isolated DeOldify colorizer.
- **Phase 3: Pipeline & Memory Manager**: Selective stage orchestrator, real-time `psutil` RAM/execution time profiler, and Colab GPU runner.
- **Phase 4: Streamlit UI**: Interactive damage mask editor, face inspector with Accept/Reject buttons, split comparison slider, and telemetry panel.
- **Phase 5: Evaluation & Documentation**: Synthetic benchmark suite (PSNR, SSIM, LPIPS), historical photo no-reference evaluation (NIQE), licensing documentation, and final project report.

---

## 6. Verification Plan & Approval Request

With these enhancements incorporated into the specification:
1. Damage detection is hybrid, interactive, and inspectable.
2. Face restoration is fully optional with configurable fidelity and explicit user accept/reject actions.
3. Every restoration stage is individually toggleable and independently testable.
4. Evaluation uses paired synthetic metrics for ground truth and no-reference indicators for real archives without unverified promises.
5. Hardware telemetry actively measures memory and execution time on your Intel Core i5-1340P.
6. A dependency pre-flight validation script is placed ahead of weight downloads, with DeOldify cleanly isolated.
7. Video restoration is deferred, keeping focus entirely on high-quality photographs.
8. Licensing for every model and checkpoint is transparently documented.
