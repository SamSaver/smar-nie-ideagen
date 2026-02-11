## Environment Creation

- Use Conda Env

```shell
conda config --add channels conda-forge
conda config --set channel_priority strict

conda create -n py38 python=3.8 -y
conda activate py38

# Core libs via conda-forge where possible
conda install -y \
  "numpy<1.26" \
  pandas \
  lxml \
  beautifulsoup4 \
  pypdf2 \
  "spacy<3.8" \
  "polars<0.20" \
  sparqlwrapper \
```

- Install Tensorflow after conda env setup

```shell
# Base TF and Metal acceleration for M1/M2
pip install "tensorflow-macos==2.12.*" "tensorflow-metal==1.0.*"
pip install --upgrade protobuf
```

- Install only pip Packages

```shell
pip install arxiv metapub openai python-dotenv
pip install "ampligraph==2.1.0"
# Inside your (Linux/amd64) Docker / Python 3.8 env
pip install "pygmtools>=0.5.4" torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install nltk
pip install -U "sentence-transformers==2.2.2" \
                "transformers==4.30.2" \
                "huggingface_hub==0.14.1" \
                "tokenizers==0.13.3" \
                "torch==1.13.1"
pip install --upgrade lxml
```

## Example Input

```shell
python -m smar_nie.orchestrator
  --prompt "Can you generate some innovative ideas for treating secondary progressive multiple sclerosis, focusing on potential new therapies, advanced treatment methods, and novel approaches to manage symptoms and slow disease progression." \
  --seeds-csv "cancer treatment, immunotherapy, chemotherapy, lung cancer therapy, oncology nursing, patient education in cancer, treatment options for cancer" \
  --out-json artifacts/runs/orchestrator_result.json
```

## Example Output

=== GENERATED NARRATIVE ===

Just as targeted therapy represents a new frontier in cancer treatment, so First-line therapy with ozanimod and siponimod could redefine the approach to secondary progressive multiple sclerosis (SPMS). Just as immunotherapy offers unprecedented survival benefits for select cancer patients, so ozanimod and siponimod, as promising immunotherapy options, could provide significant benefits for patients with SPMS experiencing relapses. Just as earlier stages of disease often dictate the success of treatment options, so addressing the slowly progressive deterioration of clinical symptoms in SPMS could lead to more favorable clinical outcomes. Just as promising results in cancer therapies encourage further exploration and development, so confirmed disease progression in SPMS should drive the pursuit of emerging therapies. Just as the new front-line therapy in oncology is reshaping treatment landscapes, so First-line therapy with ozanimod could become a cornerstone in managing SPMS, offering hope for slowing disease progression and improving patient quality of life.

Next steps:

- Investigate ozanimod's efficacy in early SPMS stages.
- Compare siponimod's impact on relapses versus steady progression.
- Assess combination therapies for enhanced SPMS outcomes.
