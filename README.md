[Project Logo](artifacts/logo.png "Awesome Logo")

# Badges

![Python](https://img.shields.io/badge/python-3.8-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-brightgreen)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange)

# SMAR + NIE IdeaGen

A hybrid knowledge‑graph reasoning system for generating novel ideas using **Node Importance Estimation (NIE)** and **Subgraph Matching with Analogical Reasoning (SMAR)**.

This repository implements the complete pipeline described in the research paper _“SMAR + NIE IdeaGen: A Knowledge‑Graph‑Driven Framework for Novel Idea Generation”_. It builds a multi‑stage reasoning process that extracts structured knowledge from text, discovers latent relationships, constructs potential idea pathways, applies analogical reasoning across domains, and finally generates natural‑language ideas using an LLM.

---

## 🔍 Overview

1. Convert the user prompt into a **prompt graph (Gp)**.
2. Auto‑build a **domain knowledge graph (Gd)**.
3. Train **ComplEx embeddings** and complete missing triples.
4. Discover **latent triples (Th)** using embedding patterns.
5. Apply **Node Importance Estimation (NIE)**.
6. Build an **analogy graph (Ga)**.
7. Use **SMAR** for subgraph matching.
8. Translate final subgraph into **natural‑language ideas**.

---

## 🛠 Environment Setup

### Conda Environment

```
conda config --add channels conda-forge
conda config --set channel_priority strict
conda create -n py38 python=3.8 -y
conda activate py38
conda install -y "numpy<1.26" pandas lxml beautifulsoup4 pypdf2 "spacy<3.8" "polars<0.20" sparqlwrapper
```

### TensorFlow (Mac M1/M2)

```
pip install "tensorflow-macos==2.12.*" "tensorflow-metal==1.0.*"
pip install --upgrade protobuf
```

### Pip Dependencies

```
pip install arxiv metapub openai python-dotenv
pip install "ampligraph==2.1.0"
pip install "pygmtools>=0.5.4" torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install nltk
pip install -U "sentence-transformers==2.2.2" "transformers==4.30.2" "huggingface_hub==0.14.1" "tokenizers==0.13.3" "torch==1.13.1"
pip install --upgrade lxml
```

### Install the Module

```
pip install -e .
```

---

## ▶️ Running the Pipeline

```
python -m smar_nie.orchestrator   --prompt "Generate innovative ideas for treating secondary progressive multiple sclerosis..."   --seeds-csv "cancer treatment, immunotherapy, chemotherapy, lung cancer therapy, oncology nursing, patient education in cancer, treatment options for cancer"   --out-json artifacts/runs/orchestrator_result.json
```

---

## 📁 Repository Structure

```
artifacts/
src/
    smar_nie/
        domain_graph/
        kge/
        llm_translation/
        latent_triples/
        nie/
        prompt_parser/
        prompts/
        smar/
        utils
        orchestrator.py
tests/
pyproject.toml
requirements.txt
README.md

```

---

## ✨ Features

- Prompt → Knowledge Graph
- Semantic chunking
- Automated domain & analogy KGs
- ComplEx embeddings + link prediction
- Latent triple discovery
- Node Importance Estimation (NIE)
- Analogical subgraph matching (SMAR)
- LLM‑based idea translation
- Full CLI orchestrator

---

## 📚 Citing the Paper

```bibtex
@article{OYELADE2025127455,
    title = {SMAR + NIE IdeaGen: A knowledge graph based node importance estimation with analogical reasoning on large language model for idea generation},
    journal = {Expert Systems with Applications},
    volume = {279},
    pages = {127455},
    year = {2025},
    issn = {0957-4174},
    doi = {https://doi.org/10.1016/j.eswa.2025.127455},
    url = {https://www.sciencedirect.com/science/article/pii/S0957417425010772},
    author = {Olaide N. Oyelade and Hui Wang and Karen Rafferty},
    keywords = {Knowledge graphs (KGs), Large language model (LLMs), Idea generation, Novelty, Analogical reasoning, Node importance estimation, Natural language processing (NLP), Isomorphic subgraphs},
    abstract = {Idea generation describes a creative process involving reasoning over some knowledge to derive new information. Traditional approaches such as mind-map and brainstorming are limited and often fail due to lack of quality ideas and ineffective methods. The reasoning capability of large language models (LLMs) have been investigated for ideation tasks and have reported interesting performance. However, these models suffer from limited logical reasoning capability which hinders the use of structural and factual real-world knowledge in discovery of latent insight and predict possible outcome when applied to ideation. In addition, the possibility of LLMs regurgitating knowledge learnt from datasets might adversely impact the degree of novel ideas the models can generate. In this paper, a two-stage logical reasoning approach is applied to initiate the search for candidate idea pathways based on the knowledge graphs (KGs) to address the problem of reasoning, domain-specificity and novelty. The divergence stage this reasoning explores utilizes a new node importance estimation (NIE) technique over KGs to discover latent connections supporting idea generation. In the convergence stage of this reasoning, subgraph matching using analogical reasoning (SMAR) is applied to find matching patterns to describe a new idea. The use of SMAR + NIE and KGs helps to achieve an improvement in reasoning over KGs before transferring such reasoning to LLMs for translation of idea into natural language. To evaluate the degree of novelty of ideas generated, a relevance-to-novelty scoring metrics is proposed based on multiple premise entailment (MPE). We combined this metric with other popular metrics to evaluate the performance of SMAR + NIE on benchmark datasets, and as well on the quality of ideas generated. Findings from the study showed that this approach demonstrates competitive performance with mainstream LLMs in idea generation tasks.}
}
```

---

## 🤝 Contributing

Pull requests are welcome.
