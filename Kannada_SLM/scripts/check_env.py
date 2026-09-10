"""
Phase 1 - Environment verification.

To confirm Python, PyTorch, and CUDA are all correctly wired up to the GPU before
touching the model at all.
"""

import sys
import platform


def main():
    print("=" * 60)
    print("KannadaSLM - Environment Check")
    print("=" * 60)

    print(f"\nPython version : {sys.version.split()[0]}")
    print(f"Platform       : {platform.platform()}")

    try:
        import torch
    except ImportError:
        print("\n[FAIL] PyTorch is not installed in this environment.")
        sys.exit(1)

    print(f"\nPyTorch version: {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available : {cuda_available}")

    if cuda_available:
        print(f"CUDA version   : {torch.version.cuda}")
        device_count = torch.cuda.device_count()
        print(f"GPU count      : {device_count}")
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"  [{i}] {props.name} - {vram_gb:.1f} GB VRAM")
    else:
        print("[WARN] No CUDA GPU detected. Training will fall back to CPU "
              "and will be extremely slow. Check your driver/CUDA install.")

    # Quick sanity tensor op on GPU if available
    if cuda_available:
        try:
            x = torch.randn(1024, 1024, device="cuda")
            y = x @ x
            torch.cuda.synchronize()
            print("\n[OK] GPU matmul sanity check passed.")
        except Exception as e:
            print(f"\n[FAIL] GPU sanity check failed: {e}")
            sys.exit(1)

    # Check the other core libraries mentioned in the doc
    for pkg in ["transformers", "datasets", "peft", "trl", "accelerate"]:
        try:
            mod = __import__(pkg)
            version = getattr(mod, "__version__", "unknown")
            print(f"{pkg:<15}: {version}")
        except ImportError:
            print(f"{pkg:<15}: NOT INSTALLED")

    try:
        import unsloth  # noqa: F401
        print(f"{'unsloth':<15}: installed")
    except ImportError:
        print(f"{'unsloth':<15}: NOT INSTALLED (optional at this stage)")

    print("\n" + "=" * 60)
    print("Environment check complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
