# MuSS Main Pipeline

This directory contains the implementation corresponding to **Multi-Shot Video and Coherent Captioning** in MuSS. In the paper, this phase transforms raw cinematic footage into structured multi-shot clips paired with narrative-coherent captions. The emphasis is not merely on clip extraction, but on enforcing both **shot-level visual purity** and **cross-shot textual coherence**.

In the MuSS framework, this pipeline serves two purposes:

- constructing a high-quality multi-shot video foundation from raw movies;
- producing coherent textual supervision for downstream training and evaluation.

## Relation to the Paper

This directory operationalizes the first half of the dataset curation pipeline described in the paper:

1. **Data Preprocessing and Shot Boundary Detection**
2. **Multi-Dimensional Cascaded Filtering Pipeline**
3. **Progressive Two-Stage Coherent Captioning**

Accordingly, the code here should be read as the engineering realization of the following design claims in the manuscript:

- raw movies are first cleaned and decomposed into physical shots;
- low-quality or semantically unstable shots are filtered through multiple criteria;
- captions are generated progressively, following a **"single-shot first, multi-shot second"** strategy.

## Conceptual Overview

The main challenge addressed by this pipeline is the mismatch between **physical shot structure** and **global textual narration**. If one only applies global captioning, local shot descriptions become imprecise; if one captions each shot independently, cross-shot descriptions often become contradictory. MuSS resolves this by introducing a progressive annotation paradigm:

- first, each shot is recaptioned independently with fine-grained local control;
- second, consecutive shots are aggregated and globally refined to restore narrative coherence.

This structure is the core rationale behind the directory split in `main-pipeline`.

## Directory Structure

```text
main-pipeline/
├── prompt/      # prompts used in caption rewriting
├── step1/       # raw-video trimming and duration preparation
├── step2/       # black-border and watermark removal
├── step3/       # auxiliary spatial cropping
├── step4/       # shot boundary detection and physical shot splitting
├── step5/       # cascaded filtering and quality scoring
├── step6/       # single-shot recaptioning and alignment verification
├── step7/       # multi-shot coherent aggregation
└── utils/       # shared utilities
```

## Stage-by-Stage Interpretation

### Step 1-3: Data Preprocessing and Shot Boundary Preparation

The first three steps contain practical preprocessing scripts for removing unwanted cinematic artifacts and preparing raw material for robust shot extraction. These scripts support the paper's claim that MuSS begins from **visually purified cinematic footage**, rather than directly consuming unprocessed movie files.

Their role is to reduce nuisance factors such as:

- black borders and letterboxing;
- watermarks;
- unstable or undesired framing artifacts.

### Step 4: Data Preprocessing and Shot Boundary Detection

`step4/` corresponds to **Data Preprocessing and Shot Boundary Detection**. Here, long movie sequences are segmented into physical shots using TransNetV2-based boundary detection and subsequent video splitting.

This stage is critical because all later captioning and evaluation in MuSS are defined over **physical shots**, not arbitrary temporal windows.

### Step 5: Multi-Dimensional Cascaded Filtering Pipeline

`step5/` implements the **Multi-Dimensional Cascaded Filtering Pipeline** described in the manuscript. It follows the four filtering dimensions highlighted in the paper:

- **semantic consistency** across frames;
- **visual aesthetic quality**;
- **text-visual describability baseline**;
- **dynamic motion filtering**.

The purpose of this stage is not only data cleaning, but also preventing degenerate supervision signals, such as:

- abrupt intra-shot semantic drift;
- visually poor or low-information clips;
- overly static scenes;
- excessively chaotic motion patterns.

The public code keeps the original OCR-area filter in `compute_text_score.py` for compatibility and adds `compute_visual_concept_score.py` as a CLIP-based visual describability baseline that more directly matches the paper wording.

### Step 6: Stage 1 - Fine-Grained Single-Shot Recaptioning

`step6/` corresponds to **Stage 1: Fine-Grained Single-Shot Recaptioning** in the paper's progressive captioning framework. Each shot is independently recaptioned using a strong VLM, optionally rewritten into a training-friendly form, and then checked via caption-video alignment scoring.

The conceptual objective here is:

- preserve local shot accuracy;
- establish strong shot-level text-video correspondence;
- discard low-alignment caption-clip pairs before multi-shot aggregation.

This is the stage that converts filtered physical shots into reliable shot-level supervision.

### Step 7: Stage 2 - Multi-Shot Coherent Aggregation

`step7/` corresponds to **Stage 2: Multi-Shot Coherent Aggregation** of the progressive captioning framework. Consecutive shots are organized with a sliding-window strategy, and then globally refined by a VLM agent under narrative constraints.

This stage realizes the paper's central coherent-captioning idea:

- first introduction of entities;
- consistent coreference across shots;
- elimination of cross-shot contradictions;
- strict alignment between output text structure and physical shot count.

In other words, `step7/` is where independent shot descriptions become a **cinematic multi-shot narrative**.

## Why This Pipeline Matters

From the perspective of the paper, this directory is not simply a preprocessing toolkit. It is the mechanism that enables MuSS to support **real cinematic storytelling** rather than a collection of isolated clips.

Its contributions to the full MuSS dataset are:

- physically accurate shot segmentation;
- high-quality filtered cinematic clips;
- locally accurate shot captions;
- globally coherent multi-shot descriptions.

These outputs form the foundation for both dataset training and benchmark construction.

## Reading Guidance for Reviewers

For readers interested in how the code maps onto the paper, the most informative path is:

1. `step4/` for physical shot decomposition
2. `step5/` for cascaded filtering
3. `step6/` for single-shot recaptioning
4. `step7/` for coherent multi-shot aggregation

This order closely follows the logic presented in the manuscript.

## Scope of This README

This README is intended as a **paper-aligned structural note**. It summarizes how the code in this directory supports the MuSS construction methodology. It is not intended to serve as a full user tutorial or deployment guide.
