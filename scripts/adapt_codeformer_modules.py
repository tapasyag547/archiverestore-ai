"""
Adapts official CodeFormer modules for pure PyTorch CPU execution without BasicSR.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "temp_cf_src"
DEST_DIR = ROOT / "src" / "core" / "codeformer"
DEST_DIR.mkdir(parents=True, exist_ok=True)

# 1. vqgan_arch.py
with open(SRC_DIR / "vqgan_arch.py", "r", encoding="utf-8") as f:
    vqgan_code = f.read()

vqgan_code = vqgan_code.replace("from basicsr.utils import get_root_logger\n", "")
vqgan_code = vqgan_code.replace("from basicsr.utils.registry import ARCH_REGISTRY\n", "")
vqgan_code = vqgan_code.replace("@ARCH_REGISTRY.register()\n", "")
vqgan_code = vqgan_code.replace("        logger = get_root_logger()\n", "        logger = None\n")
# Replace any logger.info with pass or print if present
vqgan_code = vqgan_code.replace("logger.info", "# logger.info")

with open(DEST_DIR / "vqgan_arch.py", "w", encoding="utf-8") as f:
    f.write(vqgan_code)
print("Adapted vqgan_arch.py")

# 2. codeformer_arch.py
with open(SRC_DIR / "codeformer_arch.py", "r", encoding="utf-8") as f:
    cf_code = f.read()

cf_code = cf_code.replace("from basicsr.archs.vqgan_arch import *", "from .vqgan_arch import *")
cf_code = cf_code.replace("from basicsr.utils import get_root_logger\n", "")
cf_code = cf_code.replace("from basicsr.utils.registry import ARCH_REGISTRY\n", "")
cf_code = cf_code.replace("@ARCH_REGISTRY.register()\n", "")

with open(DEST_DIR / "codeformer_arch.py", "w", encoding="utf-8") as f:
    f.write(cf_code)
print("Adapted codeformer_arch.py")

# 3. parsenet.py
with open(SRC_DIR / "parsenet.py", "r", encoding="utf-8") as f:
    parse_code = f.read()

with open(DEST_DIR / "parsenet.py", "w", encoding="utf-8") as f:
    f.write(parse_code)
print("Adapted parsenet.py")

# 4. align_trans.py
with open(SRC_DIR / "align_trans.py", "r", encoding="utf-8") as f:
    align_code = f.read()

with open(DEST_DIR / "align_trans.py", "w", encoding="utf-8") as f:
    f.write(align_code)
print("Adapted align_trans.py")

# 5. retinaface_net.py
with open(SRC_DIR / "retinaface_net.py", "r", encoding="utf-8") as f:
    rf_net_code = f.read()

with open(DEST_DIR / "retinaface_net.py", "w", encoding="utf-8") as f:
    f.write(rf_net_code)
print("Adapted retinaface_net.py")

# 6. retinaface_utils.py
with open(SRC_DIR / "retinaface_utils.py", "r", encoding="utf-8") as f:
    rf_utils_code = f.read()

with open(DEST_DIR / "retinaface_utils.py", "w", encoding="utf-8") as f:
    f.write(rf_utils_code)
print("Adapted retinaface_utils.py")

# 7. retinaface.py
with open(SRC_DIR / "retinaface.py", "r", encoding="utf-8") as f:
    rf_code = f.read()

rf_code = rf_code.replace("from facelib.detection.align_trans import", "from .align_trans import")
rf_code = rf_code.replace("from facelib.detection.retinaface.retinaface_net import", "from .retinaface_net import")
rf_code = rf_code.replace("from facelib.detection.retinaface.retinaface_utils import", "from .retinaface_utils import")
rf_code = rf_code.replace("from basicsr.utils.misc import get_device\n", "")
rf_code = rf_code.replace("device = get_device()", "device = torch.device('cpu')")

with open(DEST_DIR / "retinaface.py", "w", encoding="utf-8") as f:
    f.write(rf_code)
print("Adapted retinaface.py")

# 8. __init__.py
with open(DEST_DIR / "__init__.py", "w", encoding="utf-8") as f:
    f.write('"""ArchiveRestore AI Isolated CodeFormer Architecture Modules"""\n')
print("Created __init__.py")
