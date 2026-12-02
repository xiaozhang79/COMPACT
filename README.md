<div align="center">

# Beyond Heuristics: Learning to Compress Visual Tokens for Video Large Language Models

<a href="https://scholar.google.com/citations?user=yYi80ToAAAAJ&hl=en">Xiao Zhang</a><sup>1,2</sup>&emsp;
<a href="https://scholar.google.com/citations?user=u_RNsOUAAAAJ&hl=en">Wang Zeng</a><sup>2</sup>&emsp;
<a href="https://scholar.google.com/citations?user=wrNd--oAAAAJ&hl=en">Sheng Jin</a><sup>2</sup>&emsp;
<a href="https://scholar.google.com/citations?user=dC9Yg2AAAAAJ&hl=en">Yunzhe Liu</a><sup>1</sup>&emsp;
<a href="https://scholar.google.com/citations?user=KZn9NWEAAAAJ&hl=en">Wentao Liu</a><sup>2</sup>&emsp;
<a href="https://scholar.google.com/citations?user=AerkT0YAAAAJ&hl=en">Chen Qian</a><sup>2</sup>&emsp;
<a href="https://scholar.google.com/citations?user=iFp1FOMAAAAJ&hl=en">Shichao Kan</a><sup>1</sup>

<sup>1</sup>Central South University&emsp;
<sup>2</sup>SenseTime Research and Tetras.AI

</div>

### Overview

We propose **COMPACT**, a novel learnable framework for video token **COM**pression via **P**rototype-guided **A**daptive **C**lus**T**ering. COMPACT first constructs initial prototypes through position-aware cross-frame clustering and then refines them through attention-based interactions. The refined prototypes guide learnable soft assignments to aggregate original visual tokens into compact representations, preserving the original visual feature space.

<img src="assets/overview.png">

<a href="https://arxiv.org/abs/2611.36139"><img src="https://img.shields.io/badge/arXiv-2611.36139-b31b1b.svg"></a>

## 🚀 News

**[2026/12]** Code is open-sourced.

**[2026/11]** COMPACT paper is released.

## 🛠️ Installation

### Clone the repository

```shell
git clone https://github.com/xiaozhang79/COMPACT
cd COMPACT
```

### Install dependencies

```shell
conda create -n COMPACT python=3.11 -y
conda activate COMPACT
pip install --upgrade pip
pip install --no-build-isolation -r requirements.txt
```

## 📂 Dataset Preparation

The video captioning and video QA training data come from [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) and [Video-R1](https://huggingface.co/datasets/Video-R1/Video-R1-data), respectively. Download and place the data in `datasets/`.

## 🏋️ Training

### LLaVA-OneVision

```shell
bash scripts/train/llava_onevision.sh
```

### LLaVA-Video

```shell
bash scripts/train/llava_video.sh
```

### InternVL3

```shell
bash scripts/train/internvl3.sh
```

## 📊 Evaluation

We use [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for evaluation.

### LLaVA-OneVision

```shell
bash scripts/eval/llava_onevision.sh
```

### LLaVA-Video

```shell
bash scripts/eval/llava_video.sh
```

### InternVL3

```shell
bash scripts/eval/internvl3.sh
```

## 💬 Contact

If you have any questions about the paper, codebase, or experimental setup, please feel free to contact [xiaozhang0479@gmail.com](mailto:xiaozhang0479@gmail.com).

## 🙏 Acknowledgement

This work is built upon [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), and [InternVL](https://github.com/OpenGVLab/InternVL). We thank them for their excellent works.

## 📢 Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{zhang2026beyond,
  title={Beyond Heuristics: Learning to Compress Visual Tokens for Video Large Language Models},
  author={Zhang, Xiao and Zeng, Wang and Jin, Sheng and Liu, Yunzhe and Liu, Wentao and Qian, Chen and Kan, Shichao},
  journal={arXiv preprint arXiv:2611.36139},
  year={2026}
}
```