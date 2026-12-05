# rulebased-concept-tree

Source code for the undergraduate research paper:  
**"The Comparison of Quantitative Characteristics of Texts Produced by Standard and Non-standard Speakers (Based on Russian and English)"**  
*Polina Hitrun (HSE University, Fundamental and Computational Linguistics, 2026)*

## Overview

This project implements a fully interpretable, **rule-based pipeline** (with no neural components at any stage) for transforming written academic texts into conceptual graphs and analyzing their macrostructural properties. 

In conceptual graphs, **vertices** represent noun phrases (lemmatized heads with local modifiers) and **edges** represent predicative, prepositional, possessive, and coordinative relations extracted from dependency trees after pronominal anaphora resolution. The resulting network topology metrics are compared against classical Second Language Acquisition (SLA) and corpus complexity metrics across four balanced subcorpora (1,000 texts per group, ~390 words mean length).

## Corpora

| Language | Standard Speakers | Non-standard Speakers |
| :--- | :--- | :--- |
| **Russian** | CoRST (КРУТ), Russian Conference Papers | RULEC (L1 English) |
| **English** | COCA, MICUSP (native), BAWE | MICUSP (non-native), REALEC (L1 Russian) |

## Repository Structure

```text
rulebased-concept-tree/
├── prepare.py              # Sentence splitting (NLTK Punkt) & TreeTagger lemmatization/POS tagging
├── sent_class.py           # Sentence/token data structures for CoNLL-X processing
├── run_maltparser.py       # Python wrapper for MaltParser dependency parsing
├── eng_rb_anaphora.py      # Rule-based 3rd-person anaphora resolution for English (Lappin & Leass adaptation)
├── ru_rb_anaphora.py       # Rule-based 3rd-person anaphora resolution for Russian (case/syntax adaptation)
├── make_graph_en.py        # Conceptual graph extraction rules for English dependency trees
├── make_graph_ru.py        # Conceptual graph extraction rules for Russian dependency trees
├── graph/                  # Core conceptual graph data structures and tests
│   ├── graph.py
│   ├── higher_dim_graph.py
│   ├── vertex.py
│   ├── edge.py
│   ├── union_edge.py
│   └── tests/
├── maltparser/             # Bundled MaltParser 1.9.2 runtime, configs, and pretrained models (.mco)
├── corpus/                 # Scripts and metadata for corpus collection and balancing
└── archive/                # Early experimental baselines (neural/WordNet anaphora, etc.; not used in final study)
```

## Pipeline Architecture

1. **Preprocessing & Morphological Tagging (`prepare.py`)**  
   Lowercasing, punctuation cleanup, sentence segmentation via `NLTK PunktSentenceTokenizer`, and POS tagging + lemmatization via **TreeTagger** exported to CoNLL-X format.
2. **Dependency Parsing (`run_maltparser.py`)**  
   Transition-based dependency parsing using bundled **MaltParser 1.9.2** with `engmalt.linear-1.7.mco` (English) and `russian.mco` (Russian).
3. **Rule-Based Anaphora Resolution (`eng_rb_anaphora.py`, `ru_rb_anaphora.py`)**  
   Adaptation of the **Lappin & Leass (1994)** salience-based algorithm restricted to 3rd-person personal, possessive, and reflexive pronouns (with expletive *it* filtering for English and morphological case checks for Russian). Resolved pronouns are replaced by their antecedents in the dependency tree prior to graph construction.
4. **Conceptual Graph Construction (`make_graph_en.py`, `make_graph_ru.py`, `graph/`)**  
   Extracts noun-phrase vertices and directed/bidirectional edges (predicates, prepositional phrases, possessives, and coordinated conjuncts) into a unified text-level graph.
5. **Quantitative & Network Analysis**  
   - **Classical metrics (7):** average word length, average syllables per word, TTR, MTLD, and mean `t-score`, `MI`, and `LogDice` for top-30 collocations.
   - **Graph metrics (10):** average degree, density, average clustering coefficient, degree assortativity, average shortest path length, diameter, and mean degree, betweenness, closeness, and eigenvector centralities.
   - **Statistical evaluation:** Pearson correlation analysis with Fisher's $z$-transformation across subcorpora and dimensionality reduction (PCA, t-SNE, ISOMAP, UMAP).

## Requirements & Setup

### System Dependencies
- **Python:** 3.11 – 3.13
- **Java Runtime Environment (JRE / JDK):** required to run `maltparser/maltparser-1.9.2.jar`
- **TreeTagger:** installed locally with English and Russian parameter files

### Python Packages
```bash
pip install -r requirements.txt
```

## Usage

1. Preprocess raw texts and generate CoNLL-X input:
   ```bash
   python prepare.py
   ```
2. Run syntactic dependency parsing via bundled MaltParser:
   ```bash
   python run_maltparser.py
   ```
3. Build conceptual graphs (with rule-based anaphora resolution):
   ```bash
   python make_graph_en.py
   python make_graph_ru.py
   ```
4. Run unit tests for graph structures:
   ```bash
   pytest graph/tests/
   ```

Or you can just run the `pipeline.py` script. It will automaticly run all other scripts.