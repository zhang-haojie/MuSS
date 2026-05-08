# MuSS S2V Pipeline

This directory contains the implementation corresponding to **Cross-Shot Matching for Subject-to-Video Generation** in MuSS. In the paper, this phase is designed to construct high-quality Subject-to-Video (S2V) supervision while explicitly eliminating the trivial **copy-paste shortcut** that affects conventional S2V datasets.

Within the overall MuSS framework, this pipeline serves as the second major construction stage:

- it extracts subject-centric representations from cinematic videos;
- it establishes cross-shot subject correspondences under disjoint contexts;
- it constructs subject-to-video pairs that require genuine novel-view generation.

## Relation to the Paper

This directory implements the methodology described in the paper under:

- **Zero-Shot Subject-Centric Extraction**
- **Cross-Shot Anti-Copy-Paste Mechanism**

The code here should therefore be understood as the practical realization of the following principles:

- subject identity should be separated from distracting cinematic background;
- reference images should not be sampled from the same target shot;
- cross-shot pairing should enforce viewpoint and temporal displacement;
- the resulting supervision should evaluate true 3D identity preservation instead of 2D memorization.

## Conceptual Overview

A naive S2V dataset can easily collapse into a shortcut setting where the model only needs to reproduce the pose and lighting of a reference frame extracted from the target clip itself. MuSS avoids this by constructing S2V data in two stages:

1. isolate reliable subject-centric representations from raw cinematic material;
2. sample reference images from **disjoint shot contexts**, rather than from the target clip.

This is the core reason why `s2v-pipeline` is organized around subject extraction, tagging, segmentation, and cross-shot matching.

## Directory Structure

```text
s2v-pipeline/
├── util_codes/                   # auxiliary local components
├── demo_dataloader.py            # example data interface
├── requirements_minimal.txt      # lightweight dependency list
├── step1_get_bbox.py             # subject proposal extraction
├── step2_get_pure_person_clip.py # subject-centric clip filtering
├── step3-0_merge_json.py
├── step3-1_get_caption.py        # subject-centric captioning
├── step3-1-get_caption_new.py
├── step4-0_merge_json.py
├── step4-1_get_tag_local.py
├── step5-0_merge_json.py
├── step5-1_offload_frame.py      # keyframe extraction
├── step5-2_get_subject_image.py  # subject masks and reference crops
├── step6-0_merge_json.py
├── step6-1_get_cluster.py        # storyline grouping / clustering
├── step6-2_get_cross-frame.py    # cross-shot subject matching
├── step6-2_get_cross-frame_ray.py
├── step6-3_merge_json.py
├── step6-4_get_flux-frame.py     # auxiliary reference synthesis
└── *.sh                          # distributed launch scripts
```

## Stage-by-Stage Interpretation

### Step 1-2: Zero-Shot Subject-Centric Extraction

The first steps identify candidate subjects and retain clips where the target identity remains sufficiently salient. This stage supports the paper's claim that MuSS performs **Zero-Shot Subject-Centric Extraction** before constructing S2V pairs.

Conceptually, these steps aim to suppress failure cases such as:

- clips dominated by background rather than subject identity;
- weak or unstable subject presence;
- ambiguous subject localization.

### Step 3: Subject-Centric Captioning

`step3/` produces subject-centered descriptions for candidate clips. This aligns with the paper's design choice of describing the subject while preserving essential contextual information such as scene layout and camera behavior.

These captions provide semantic grounding for later entity extraction and matching.

### Step 4: Tag Extraction

`step4/` extracts concise entity or environment tags from the subject-centric captions. In the MuSS pipeline, these tags guide later grounding and segmentation stages by turning free-form description into a more operational set of subject cues.

This stage is important because the subsequent perception modules rely on explicit entity priors rather than only raw text.

### Step 5: Subject Masking and Reference Image Construction

`step5/` realizes the paper's automated perception pipeline:

- GroundingDINO proposes subject regions;
- SAM 2.1 refines them into masks;
- subject crops and related scores are produced as high-fidelity identity references.

This is the stage that decouples subject identity from cinematic background, which is one of the key scientific motivations of MuSS.

### Step 6: Cross-Shot Anti-Copy-Paste Mechanism

`step6/` is the core of the MuSS S2V construction strategy. It performs storyline grouping, cross-shot matching, and additional verification or augmentation of reference imagery.

Its role in the paper is to enforce that:

- the reference image comes from a disjoint context;
- the target shot and reference shot are separated in time or viewpoint;
- the model is forced to learn identity-preserving generation under novel views.

In the public implementation, `step6-2_get_cross-frame.py` exposes this isolation explicitly through:

- `--min_intervening_shots`, defaulting to `1`;
- `--min_frame_gap`, defaulting to `32`;
- `--verified_pairs_json`, an optional GPT-4o/manual verification filter for retaining only approved cross-shot pairs.
- `--pair_preview_folder`, an optional folder for saving subject crop previews used by verification.

Each saved pair includes `temporal_gap_shots`, `temporal_gap_frames`, and `pair_key` so the anti-copy-paste constraint is auditable.

For the optional verification pass, run `verify_cross_frame_pairs.py` on the first-pass match outputs. It supports `local`, `openai`, and `gemini` modes and produces a JSON file that can be passed back through `--verified_pairs_json`.

This stage is therefore the direct implementation of the **Cross-Shot Anti-Copy-Paste Mechanism** introduced in the manuscript.

## Scientific Role in MuSS

From the perspective of the paper, this directory is not merely an annotation utility for S2V data. Its main contribution is to make the S2V portion of MuSS fundamentally different from conventional datasets that unintentionally reward shortcut learning.

The outputs of this pipeline are designed to support:

- robust subject reference extraction;
- cross-shot subject pairing under context displacement;
- evaluation of genuine 3D structural consistency;
- benchmark settings where trivial pose-copying is explicitly disfavored.

## Reading Guidance for Reviewers

For readers primarily interested in the methodological mapping to the paper, the most informative order is:

1. `step1_get_bbox.py`
2. `step2_get_pure_person_clip.py`
3. `step3-1_get_caption.py`
4. `step5-2_get_subject_image.py`
5. `step6-2_get_cross-frame.py`

This reading order mirrors the progression from subject extraction to anti-copy-paste pair construction described in the manuscript.

## Scope of This README

This README is intended as a **paper-facing explanation** of how the S2V construction phase is organized in code. It summarizes the role of each stage in the MuSS methodology, rather than providing a complete user manual.
