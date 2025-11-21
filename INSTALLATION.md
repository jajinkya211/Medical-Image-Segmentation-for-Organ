# Installation Guide

This guide will help you set up the medical image segmentation project.

## Quick Start

### Step 1: Navigate to Project Directory

```bash
cd /path/to/-Medical-Image-Segmentation-for-Organ
```

### Step 2: Install the Package

**Option A: Install in Editable Mode (Recommended for Development)**

```bash
pip install -e .
```

This installs the package so you can edit the code and see changes immediately.

**Option B: Regular Installation**

```bash
pip install .
```

### Step 3: Verify Installation

```bash
python -c "import medical_segmentation; print('Success!')"
```

If you see "Success!", the installation worked!

## For Jupyter Notebook Users

### Method 1: Install the Package (Recommended)

```bash
# In your terminal
cd /path/to/-Medical-Image-Segmentation-for-Organ
pip install -e .

# Then start Jupyter
jupyter notebook
```

### Method 2: Add to Python Path (Quick Fix)

Add this cell at the **very beginning** of your notebook:

```python
import sys
import os

# Add project directory to Python path
project_dir = os.path.abspath('.')  # Adjust if needed
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

print(f"Added to path: {project_dir}")

# Now you can import
from medical_segmentation.models import UNet
```

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'medical_segmentation'"

**Solutions:**

1. **Make sure you're in the right directory:**
   ```bash
   pwd  # Should show the project directory
   ls   # Should show medical_segmentation folder
   ```

2. **Install the package:**
   ```bash
   pip install -e .
   ```

3. **Check your Python environment:**
   ```bash
   which python
   pip list | grep medical
   ```

4. **For Jupyter, make sure you're using the right kernel:**
   - In Jupyter, go to Kernel → Change Kernel
   - Select the environment where you installed the package

### Issue: "No module named 'torch'"

Install PyTorch and other dependencies:

```bash
pip install -r requirements.txt
```

### Issue: "Permission denied"

Use `--user` flag:

```bash
pip install --user -e .
```

## Virtual Environment Setup (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Linux/Mac:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install the package
pip install -e .

# Install Jupyter in the same environment
pip install jupyter

# Start Jupyter
jupyter notebook
```

## GPU Support

For GPU training, install PyTorch with CUDA:

```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For CPU only
pip install torch torchvision
```

## Verify GPU is Working

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

## Complete Setup Example

```bash
# 1. Clone or navigate to project
cd /path/to/-Medical-Image-Segmentation-for-Organ

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install the package
pip install -e .

# 5. Verify
python -c "import medical_segmentation; print('Installation successful!')"

# 6. (Optional) Start Jupyter
jupyter notebook
```

## Need Help?

If you're still having issues:

1. Check that you're in the project directory
2. Verify Python version: `python --version` (should be 3.8+)
3. Check pip version: `pip --version`
4. Try reinstalling: `pip uninstall medical_segmentation && pip install -e .`

For more help, open an issue on GitHub with:
- Your Python version
- Your OS
- The complete error message
- Output of `pip list`
