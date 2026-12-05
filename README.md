<h1 align="center">🔄 CoheDancers</h1>
<h3 align="center">Enhancing Interactive Group Dance Generation through Music-Driven Coherence Decomposition</h3>

<p align="center">
  <a href="https://dl.acm.org/doi/epdf/10.1145/3746027.3755267">
    <img src="https://img.shields.io/badge/Paper-ACM_DL-0085CA?logo=acm&logoColor=white" alt="Paper">
  </a>
  <a href="https://sun-happy-ykx.github.io/CoheDancers/">
    <img src="https://img.shields.io/badge/Project-Page-2ea44f?logo=githubpages&logoColor=white" alt="Project Page">
  </a>
  <a href="#code">
    <img src="https://img.shields.io/badge/Training-Code-4169e1?logo=github&logoColor=white" alt="Training Code">
  </a>
</p>

<p align="center">
  <img src="./cohedancersteaser.png" width="90%" alt="CoheDancers teaser">
</p>

> **Abstract**: Dance generation is crucial and challenging, particularly in domains like dance performance and virtual gaming. In the current body of literature, most methodologies focus on Solo Music2Dance. While there are efforts directed towards Group Music2Dance, these often suffer from a lack of coherence, resulting in aesthetically poor dance performances. Thus, we introduce CoheDancers, a novel framework for Music-Driven Interactive Group Dance Generation. CoheDancers aims to enhance group dance generation coherence by decomposing it into three key aspects: synchronization, naturalness, and fluidity. Correspondingly, we develop a Cycle Consistency based Dance Synchronization strategy to foster music-dance correspondences, an Auto-Regressive-based Exposure Bias Correction strategy to enhance the fluidity of the generated dances, and an Adversarial Training Strategy to augment the naturalness of the group dance output. Collectively, these strategies enable CoheDancers to produce highly coherent group dances with superior quality. Furthermore, to establish better benchmarks for Group Music2Dance, we construct the most diverse and comprehensive open-source dataset to date, I-Dancers, featuring rich dancer interactions, and create comprehensive evaluation metrics. Experimental evaluations on I-Dancers and other extant datasets substantiate that CoheDancers achieves unprecedented state-of-the-art performance. Code will be released.

---



## 📢 Announcement

🎉 **I-Dancers dataset is now available!**  
Download link is provided below.



## 📚 Dataset

We provide the **I-Dancers** dataset, which includes processed music features, semantic music embeddings, SMPL-based 3D motion sequences, and raw audio clips.

### 📥 Download

-  Download the **I-Dancers** dataset from [Google Drive ](https://drive.google.com/file/d/1thPHdtJ3XltC-0B_WBYJyKztETzCcvBq/view?usp=sharing).

### 🧩 Dataset Structure

```
I-Dancers/
    ├── librosa/     # Music features extracted with Librosa (MFCC, chroma, tempogram, onset, etc.)
    ├── mert/        # High-level semantic music embeddings from MERT
    ├── motion/      # SMPL motion sequences (pose + translation)
    └── music/       # Raw audio files (.wav)
```



<a id="code"></a>

## 🚀 Code

### 🛠️ Set up the Environment

To set up the necessary environment for running this project, follow the steps below:

1. **Create a new conda environment**

   ```bash
   conda create -n CoheD_env python=3.10
   conda activate CoheD_env
   ```

2. **Install PyTorch and dependencies**

   ```bash
   conda install pytorch torchvision torchaudio cudatoolkit=11.6 -c pytorch -c conda-forge
   conda install --file requirements.txt
   ```

---

## 📦 Download Additional Resources

Both the demo and evaluation need the following files under the project root:

| Resource | Path |
| --- | --- |
| Group GPT checkpoint | `output/group_gpt/500/Model/model.pth` |
| Retrieval checkpoint | `output/MD-Retrieval/60/Model/model.pth` |
| Normalization statistics | `Pretrained/mean.pt` and `Pretrained/std.pt` |
| SMPL female model | `Pretrained/SMPL/SMPL_FEMALE.pkl` |

The I-Dancers archive linked above provides the evaluation data for
`test_gpt.py`, which reads from `I-Dancers/`. The demo reads from `demo/`.
The checkpoints and normalization files are separate from the dataset download.

---

## 🧩 Directory Structure

After downloading the necessary data and models, ensure the directory structure follows the pattern below:

```
CoheDancers/
    │
    ├── demo/                   
    ├── output/                 
    ├── Pretrained/             
    ├── I-Dancers/                               
    ├── utils/                  
    ├── requirements.txt
    ├── demo_gpt.py                     
    └── test_gpt.py     
```

---

## 🏋️ Training

Training code and instructions will be released soon.  
**Coming soon...**

---

## 📏 Evaluation

### 🎬 1. Generate Dance Sequences

To generate a sample dance based on a demo music clip:

```bash
python demo_gpt.py
```

This will generate the dance motion corresponding to the given music.

### 🧪 2. Evaluate Dance Quality

To evaluate the model’s performance using the defined metrics:

```bash
python test_gpt.py
```


---

## 📄 Citation

```bibtex
@inproceedings{10.1145/3746027.3755267,
  author = {Yang, Kaixing and Tang, Xulong and Wu, Haoyu and Qin, Biao and Liu, Hongyan and He, Jun and Fan, Zhaoxin},
  title = {CoheDancers: Enhancing Interactive Group Dance Generation through Music-Driven Coherence Decomposition},
  year = {2025},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia}
}

```
