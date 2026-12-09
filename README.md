# STH-Net

> **Status**: This repository contains code for our paper currently under review.
>
> **Full code, documentation, and publicly shareable dataset annotations will be released upon paper acceptance.**

## 📄 Paper Information

- **Title**: STH-Net: Direction-Aware Triangular Representation for Unambiguous Hair Structure Analysis in Trichoscopy
- **Authors**: Chenquan Gong, Yiping Su, Su Ruan, Haigen Hu, Xiaoqin Zhang
- **Venue**: Under review at Pattern Recognition

## 🎯 Key Contributions

- A triangular hair representation that jointly encodes follicular opening location, shaft width, and growth direction, resolving the 180° directional ambiguity of rotated bounding boxes.
- A unified detection framework incorporating Hierarchical Hair Triangle Fusion (HHTF) and Kanizsa Triangle Perception Module (KTPM).
- Support for multiple modern backbone networks (ResNet, ConvNeXt, EfficientNet, etc.).
- Extensive experimental validation on three trichoscopic datasets.

## 📊 Results Summary

Our method demonstrates competitive performance compared to existing approaches:

- Improved hair structure detection and geometric parameter estimation.
- Cross-dataset transferability across different hair appearances and imaging conditions.
- Good agreement between predicted trichoscopic indices and expert measurements.
- Efficient inference for quantitative trichoscopic analysis.

*Detailed quantitative results will be disclosed upon paper publication.*

## 🔧 Code Availability

### Current Status

This repository currently contains:

- Core model architecture
- Training and evaluation framework
- Basic documentation

### Upon Paper Acceptance

We will release:

- ✅ Complete training code with detailed configurations
- ✅ Comprehensive documentation
- ✅ Data preprocessing scripts
- ✅ Evaluation protocols
- ✅ Visualization tools
- ✅ Triangle-based annotations for FDU_HairFollicleDataset and Hair Follicle_indi

The clinical Long-Hair Dataset can be made available upon reasonable request to the corresponding author, subject to institutional review and approval.

## 🚀 Quick Preview

**Model Architecture Overview:**

```python
from model import HairTriangleDetector

model = HairTriangleDetector(
    backbone_name='...',
    use_fccm=True,    # Follicle-Centered Circular Context
    use_ote=True,     # Orientation-aware Triangle Encoding
    use_tpa=True      # Triangle Parameter Adapter
)
```

## 📦 Dependencies

The experimental environment used in our paper:

```
Python 3.9.18
PyTorch 2.7.1+cu118
CUDA 11.8
```

*Full requirements will be provided in `requirements.txt` upon code release.*

## 📖 How to Use (Preview)

### Installation

```bash
git clone https://github.com/guichaobiao/STH-Net.git
cd STH-Net
```

*Full installation and training instructions will be provided upon release.*

### Inference

```bash
python demo_inference.py --image path/to/image.jpg --checkpoint path/to/model.pth
```

## 📅 Timeline

- **Code and Annotation Release**: Upon paper acceptance
- **Updates**: Please check back regularly or watch this repository

## 📧 Contact

For questions regarding this work:

- **Corresponding Author**: Haigen Hu (hghu@zjut.edu.cn)
- **Issues**: Please use GitHub Issues after full release

## 📝 Citation

Full citation information will be updated upon publication.

## 🔒 License

This code will be released under the MIT License upon paper acceptance.

## ⭐ Star This Repository

If you're interested in this work, please consider starring this repository to stay updated on the release!

---

**Note for Reviewers**: If you are reviewing our paper and need access to any additional code or resources, please contact us through the paper submission system.
