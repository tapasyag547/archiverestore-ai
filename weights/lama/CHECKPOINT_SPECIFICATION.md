# ArchiveRestore AI — LaMa Checkpoint Specification & Provenance

## 1. Model Overview & Checkpoint Identification
- **Model Name**: Large Mask Inpainting with Fast Fourier Convolutions (`big-lama`)
- **Publisher / Authors**: Roman Suvorov, Elizaveta Logacheva, Anton Mashikhin, Anastasia Khabibulina, Roman Alekseev, Noranart Vesdapunt, Victor Lempitsky (Samsung AI Center Moscow, Skolkovo Institute of Science and Technology)
- **Publication**: *Resolution-robust Large Mask Inpainting with Fourier Convolutions*, IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2022.
- **Repository**: https://github.com/advimman/lama
- **Model Architecture**: ResNet-like generator with Fast Fourier Convolutions (FFC) in residual blocks, providing image-wide receptive fields in early layers.

## 2. Checkpoint Source & Hosting Details
- **Target File**: `big-lama.pt`
- **Format**: TorchScript JIT Traced Model (`torch.jit`)
- **Direct Download URL**: `https://huggingface.co/fashn-ai/LaMa/resolve/main/big-lama.pt`
- **Community Mirror Backup**: `https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip`
- **Target Local Path**: `weights/lama/big-lama.pt`
- **Expected File Size**: $\approx 208.4$ MB ($218,527,872$ bytes)

## 3. License Terms, Restrictions & Attribution
- **Source Code License**: Apache License 2.0 (Permissive open source)
- **Checkpoint License & Provenance**: The `big-lama` weights were trained on the **Places2 (Places365-Standard)** dataset.
  - The Places2 Dataset Terms of Use mandate: *"Places is an academic research database... The images in Places are available for non-commercial research and/or educational purposes."*
  - Consequently, the model weights inherit these non-commercial restrictions, cataloged under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.
- **Permitted Use in ArchiveRestore AI**: Strictly for non-commercial academic demonstration, university evaluation, and historical preservation research.
- **Prohibited Use**: Any commercial redistribution, monetization, or proprietary licensing without commercial re-licensing from MIT/Samsung.
- **Mandatory Attribution**:
  ```bibtex
  @article{suvorov2022resolution,
    title={Resolution-robust Large Mask Inpainting with Fourier Convolutions},
    author={Suvorov, Roman and Logacheva, Elizaveta and Mashikhin, Anton and Khabibulina, Anastasia and Alekseev, Roman and Noranart, Vesdapunt and Lempitsky, Victor},
    journal={IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    year={2022}
  }
  ```

## 4. Verification Protocol
1. Stream download to `weights/lama/big-lama.pt.tmp`.
2. Compute full SHA-256 checksum in 1 MB chunks.
3. Validate non-empty file size ($\approx 208$ MB).
4. Rename atomically to `weights/lama/big-lama.pt`.
5. Execute isolated PyTorch `torch.jit.load(..., map_location='cpu')` smoke test.
