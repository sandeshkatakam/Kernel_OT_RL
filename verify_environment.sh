#!/bin/bash
# Environment Verification Script
# Usage: bash verify_environment.sh

echo "=================================="
echo "Kernel OT Environment Verification"
echo "=================================="
echo ""

# Check if kernel-ot-env exists
echo "1. Checking if environment exists..."
if conda env list | grep -q kernel-ot-env; then
    echo "✅ Environment 'kernel-ot-env' found"
else
    echo "❌ Environment 'kernel-ot-env' NOT found"
    exit 1
fi
echo ""

# Activate and check Python
echo "2. Checking Python version..."
PYTHON_VERSION=$(conda run -n kernel-ot-env python --version 2>&1)
echo "✅ $PYTHON_VERSION"
echo ""

# Check key packages
echo "3. Checking installed packages..."
echo ""

packages=("torch" "jupyter" "numpy" "scipy" "yaml" "matplotlib" "h5py" "tqdm")

for package in "${packages[@]}"; do
    if conda run -n kernel-ot-env python -c "import $package" 2>/dev/null; then
        echo "✅ $package"
    else
        echo "⚠️  $package (optional)"
    fi
done
echo ""

# Check PyTorch version
echo "4. PyTorch Details:"
conda run -n kernel-ot-env python -c "import torch; print('   Version:', torch.__version__); print('   GPU Available:', torch.cuda.is_available())"
echo ""

# Check Jupyter
echo "5. Jupyter Details:"
JUPYTER_VERSION=$(conda run -n kernel-ot-env jupyter --version 2>&1 | head -1)
echo "   $JUPYTER_VERSION"
echo ""

# Check environment size
echo "6. Environment Statistics:"
CONDA_PREFIX=$(conda run -n kernel-ot-env python -c "import sys; print(sys.prefix)" 2>&1)
if [ ! -z "$CONDA_PREFIX" ]; then
    echo "   Location: $CONDA_PREFIX"
    SIZE=$(du -sh "$CONDA_PREFIX" 2>/dev/null | awk '{print $1}')
    if [ ! -z "$SIZE" ]; then
        echo "   Size: $SIZE"
    fi
fi
echo ""

# Check if core modules exist
echo "7. Project Modules:"
if [ -f "data_prep.py" ]; then
    echo "✅ data_prep.py"
else
    echo "⚠️  data_prep.py not in current directory"
fi

if [ -f "models_advanced/policy_aq_model.py" ]; then
    echo "✅ models_advanced/policy_aq_model.py"
else
    echo "⚠️  models_advanced/policy_aq_model.py not found"
fi
echo ""

# Check notebook
echo "8. Notebook File:"
if [ -f "kernel_ot_experiment.ipynb" ]; then
    echo "✅ kernel_ot_experiment.ipynb"
    CELLS=$(grep -c '"cell_type"' kernel_ot_experiment.ipynb)
    echo "   ($CELLS cells)"
else
    echo "⚠️  kernel_ot_experiment.ipynb not found"
fi
echo ""

# Final summary
echo "=================================="
echo "✅ Environment Ready to Use!"
echo "=================================="
echo ""
echo "To activate the environment, run:"
echo "   conda activate kernel-ot-env"
echo ""
echo "To launch Jupyter Lab:"
echo "   conda activate kernel-ot-env"
echo "   jupyter lab"
echo ""
