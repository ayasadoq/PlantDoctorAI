# Candidate training and evaluation sources

## Suitable to acquire now

### Morocco citrus field images

- **Source:** [Mendeley Data, version 1](https://data.mendeley.com/datasets/kzt9ksmtn2/1), DOI `10.17632/kzt9ksmtn2.1`.
- **Contents:** 610 orchard images from Fès-Meknès, with four visual categories and metadata. License shown on the source record: CC BY 4.0.
- **Use:** local citrus baseline and field-like evaluation. Do not treat the “-like” visual labels as confirmed pathogen diagnoses.
- **Status:** metadata CSV and full 467 MiB archive are staged locally; the archive was integrity-checked and unpacked. Audit report: `processed/morocco_citrus_audit.json`.

### BDLemonLeaf (Bangladesh lemon supplement)

- **Source in workspace:** [Mendeley Data, version 5](https://data.mendeley.com/datasets/643f5bbc2t/5), DOI `10.17632/643f5bbc2t.5`.
- **Contents:** 3,513 lemon-leaf photos collected in Dhaka, with 14 labels (healthy plus 13 disease, pest, or deficiency categories). License shown on the source record: CC BY 4.0.
- **Newer version:** Version 6 contains 3,431 images and bounding boxes, but is not the archive currently on disk.
- **Use:** a possible extra citrus training source and comparison set for labels that can be carefully aligned. It is from Bangladesh, not Morocco, and must stay out of the Morocco field test. Preserve source/country on every sample.
- **Status:** Version 5 `Root.zip` is staged at `raw/Root.zip`, archive CRC check passed, 3,513 images safely extracted to `raw/bdlemonleaf_v5/`, and a source-preserving manifest/audit are in `processed/bdlemonleaf_v5_manifest.csv` and `processed/bdlemonleaf_v5_audit.json`. Candidate label matches and limits are in `label_mapping.md`.

### Lemon leaf diseases (Bangladesh)

- **Source:** [Mendeley Data, version 1](https://data.mendeley.com/datasets/9ywvpv3xtg/1), DOI `10.17632/9ywvpv3xtg.1`.
- **Contents:** 4,775 naturally lit lemon-leaf images across nine symptom classes; source record lists CC BY 4.0.
- **Use:** a promising extra source for representation learning and shared-class comparison. It is from Bangladesh, so keep it separate from Moroccan evaluation and review label mappings before combining.
- **Status:** identified; not downloaded because its 985 MB archive is a non-Moroccan supplement and the transfer was very slow. Revisit after the first Morocco-focused baseline.

### Citrus fruits and leaves (Pakistan; small optional pretraining source)

- **Source:** [Rauf et al., Mendeley version 2](https://data.mendeley.com/datasets/3f83gxmv57/2), DOI `10.17632/3f83gxmv57.2`; also listed in the [TensorFlow Datasets catalog](https://www.tensorflow.org/datasets/catalog/citrus_leaves).
- **Contents:** Mendeley says 759 images total, including 609 leaves and 150 fruit images, at 256 × 256 pixels, collected in Sargodha, Pakistan. Images were manually annotated by a named horticulture expert. The TFDS export provides 594 leaf images in four classes (Black Spot, Canker, Greening, Healthy), dropping Melanose due to very small counts and non-leaf files; TFDS lists a 63.87 MiB download and CC BY 4.0.
- **Setting/fit:** a literature review describes the leaf images as detached and photographed against a homogeneous gray background, while fruit images were collected on plants. Treat the leaf subset as controlled-background data, weak for field deployment.
- **Use:** optional representation-learning/pretraining comparison only. Do not use it as a Morocco test set or merge disease labels: Black Spot/Canker/Greening are not established matches for our Morocco visual categories, and the current ONSSA information says HLB is not detected in Morocco.
- **Status:** candidate identified and license verified; not acquired. Prefer the 594-leaf TFDS export if proceeding, rather than mixing the 150 fruit images into a leaf-photo classifier.

## Additional sources checked after the first transfer comparison

### Possible second Morocco citrus set (duplicate risk; not acquired)

- **Source:** [Field-Based Citrus Leaf Disease Image Dataset, version 1](https://data.mendeley.com/datasets/szsms728jf/1), DOI `10.17632/szsms728jf.1`.
- **Claimed contents:** 611 healthy/Greasy Spot/Greening/California Red Scale images from Fès-Meknès, manually annotated with domain-expert assistance, CC BY 4.0.
- **Status:** not downloaded. It has the same contributor, near-identical description, region, categories, and count as the already-staged 610-image Morocco set. It may be a duplicate, re-upload, or a one-image revision. Do not treat it as 611 new images until image hashes and metadata establish independence.

### LemonLENS (Bangladesh; optional research supplement)

- **Source:** [LemonLENS v2](https://data.mendeley.com/datasets/ccwh64fr2r/2), DOI `10.17632/ccwh64fr2r.2`.
- **Claimed contents:** 4,500 smartphone images across nine visible symptom classes from Chandpur, Bangladesh; CC BY 4.0. The source lists two archives of 2.65 GB and 4.13 GB.
- **Use/status:** potentially useful for broader lemon image representation, but not Morocco evaluation. It is a large download from Bangladesh, where the prior small cross-source probe transferred poorly and a controlled supplement trial did not improve Morocco test performance. Defer acquisition unless later experiments show a clear reason.

### Large-Scale Lemon Leaf Disease and Pest dataset (likely overlaps BDLemonLeaf)

- **Source:** [Mendeley record](https://data.mendeley.com/datasets/8d9fv6kpt3), version 2 DOI reported as `10.17632/8d9fv6kpt3.2`; [NLM Catalog record](https://datasetcatalog.nlm.nih.gov/dataset?q=0003453516).
- **Claimed contents:** about 17,586 Bangladesh lemon images from four sites, 18 labels, expert-reviewed, CC BY 4.0; images reportedly captured with three smartphone models.
- **Status:** do not download yet. Dataset-comparison metadata says it was merged with BDLemonLeaf and some category counts match BDLemonLeaf v5 exactly, so a large portion may duplicate images already staged. Version history/counts also vary across catalog entries. Check the actual version file list and image hashes first if it becomes a candidate.

### Zenodo citrus disease dataset (rights unclear; not acquired)

- **Source:** [Zenodo record 10450043](https://zenodo.org/records/10450043).
- **Claimed contents:** 1,944 images of anthracnose, canker, and leafminer; a 195.9 MB RAR file is listed.
- **Status:** the record does not state a license in its rights field, and the collection location/label method are unclear. Do not use for training or commercial deployment until rights and provenance are clarified.

### TOM2024 (Burkina Faso)

- **Source:** [Mendeley Data, version 1](https://data.mendeley.com/datasets/3d4yg89rtr/1), DOI `10.17632/3d4yg89rtr.1`.
- **Contents:** 25,844 raw and 12,227 labeled images of tomato, onion, and maize; 30 classes, collected in Burkina Faso. The record lists CC BY 4.0.
- **Use:** potentially useful regional comparison data for tomato and maize. Keep provenance and country labels; never call it Morocco-specific. Check class definitions and deduplicate before merging.
- **Status:** identified, not downloaded.

### Ghana CCMT crop pest and disease images

- **Source:** [Mendeley Data, version 1](https://data.mendeley.com/datasets/bwh3zbpkpv/1), DOI `10.17632/bwh3zbpkpv.1`.
- **Contents:** 24,881 raw images from Ghana covering cashew, cassava, maize, and tomato; expert-validated labels and varied field backgrounds. The record lists CC BY 4.0.
- **Use:** a regional field-image supplement, with country/source kept explicit. The tomato labels are broad and will need harmonization.
- **Status:** identified, not downloaded.

### Brazilian greenhouse tomato images

- **Source:** [Mendeley Data, version 2](https://data.mendeley.com/datasets/kt64b2kh89/2), DOI `10.17632/kt64b2kh89.2`.
- **Contents:** 15,260 images across seven healthy, disease, and pest combinations; CC BY 4.0.
- **Use:** tomato-specific supplementary training. Greenhouse origin and Brazil domain differ from target farms in Morocco; exclude from Morocco field evaluation.
- **Status:** identified, not downloaded.

## Relevant but not currently downloadable

### DeepLeafSet (Morocco tomato)

A 2025 paper describes 18,159 annotated tomato images from 13 greenhouses, including UM6P/DeepLeaf experimental farms and private farms. It calls DeepLeafSet private and says it was stored in Azure, but the paper provides no public dataset download link. It is a strong potential source if the authors later publish access, but it is not in the current public-data plan. [Paper](https://ijai.iaescore.com/index.php/IJAI/article/download/25307/14463)

## Use only with additional rights review

- **PlantDoc:** 2,598 web-scraped, field-like images and useful crop overlap. Although the repository states CC BY 4.0, its paper says images were scraped from search engines; the dataset-level license may not clear each image’s copyright. Do not include in a commercial training bundle until image-level rights are resolved. [Repository](https://github.com/pratikkayal/PlantDoc-Dataset) · [Paper](https://arxiv.org/abs/1911.10317)
- **PlantVillage:** large, useful controlled-background baseline, but weak evidence for field performance and inconsistent licensing statements across mirrors. Verify the original image terms before commercial use. Do not evaluate Morocco field readiness on this dataset alone. [TensorFlow Datasets record](https://github.com/tensorflow/datasets/blob/master/docs/catalog/plant_village.md)

## Pretrained model candidates

- **Citrus ConvNeXt:** [Hugging Face model card](https://huggingface.co/ixrbhii/citrus-disease-convnext), CC BY 4.0, eight orange/lemon categories, 99.5% reported on 425 held-out images from the same source datasets. It has no independent Morocco evaluation and only a possible healthy-class overlap with our four local labels. A local download attempt was stopped because the transfer was impractically slow; no partial model is kept.
- **PlantVillage MobileNetV2:** [Hugging Face model card](https://huggingface.co/neghani/plantvillage-mobilenetv2), Apache 2.0, 38 classes across 14 crops. The card reports 99.17% on a PlantVillage split but 16% correct-and-confident on a small 25-image real-world check. It is a research comparison, not a direct farmer-facing model.

## Data handling rules

1. Keep each source and its original labels separate until a reviewed class mapping exists.
2. Preserve source URL, version/DOI, license, citation, original split, and country on every image or in an equivalent manifest.
3. Detect duplicate images across sources and prevent related plant/tree images from crossing evaluation splits where grouping metadata exists.
4. Do not use dataset scores as claims of real-world accuracy. Establish an evaluation set from independently confirmed cases before making farmer-facing diagnostic claims.
