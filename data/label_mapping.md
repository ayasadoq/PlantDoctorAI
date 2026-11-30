# Candidate citrus label mappings

Keep source labels separate until a qualified reviewer confirms the label definitions and representative images. Similar names alone do not mean that two classes show the same condition.

## Morocco target labels

The local dataset categories are:

- Apparently healthy
- Greasy-spot-like symptoms
- Greening-like symptoms
- California-red-scale-like signs

They are visual categories, not verified diagnoses.

## BDLemonLeaf v5 (Bangladesh lemon)

Potential shared labels with the Morocco set:

| BDLemonLeaf label | Possible Morocco label | Status |
|---|---|---|
| Healthy | Apparently healthy | Same general visual concept; candidate for a healthy-vs-not-healthy experiment after checking image quality and annotation rules. It is not a disease diagnosis. |
| Greening | Greening-like symptoms | **Do not treat as the same Moroccan disease label.** The source folder says Greening, but that does not prove lab confirmation. ONSSA stated in 2025 that HLB had not been detected in Morocco; an older 2020 bulletin says it had been reported historically and was kept under control. The Morocco dataset label is explicitly only "Greening-like symptoms." This can be an appearance-only research comparison, never an HLB diagnosis or a merged disease class. |

These BDLemonLeaf labels have no matching Morocco category and must stay separate: Anthracnose, Bacterial Blight, Black Spot, Citrus Canker, Citrus Hindu Mite, Citrus Leafminer, Curl Leaf, Deficiency, Dry leaf, Melanose, and Spider Mites.

In particular, **Black Spot is not the same disease as Greasy Spot**: they have different causal organisms. EPPO describes both separately and lists greasy spot as a quarantine pest for Morocco and Israel. **Hindu Mite or Spider Mites are not California Red Scale**. Do not merge these based on a vague resemblance. Greening and nutrient deficiency can also look alike in leaves; Morocco's ONSSA bulletin notes greening can cause deficiency-like leaf symptoms. A photo class should therefore be described as symptom similarity, not confirmed HLB.

## What this means for the first model experiment

Use the Bangladesh data only in carefully isolated appearance/representation experiments. Healthy is the only plausible shared target category; even that requires checking annotation/image definitions. Do not merge Bangladesh Greening into the Moroccan Greening-like class as a disease label. Keep dataset source and original label on every sample, report results separately, and never use Bangladesh images in Morocco evaluation. Keep Morocco's greasy-spot-like and California-red-scale-like groups out of Bangladesh disease mapping because there is no equivalent source class.

Evidence checked: the Mendeley v5 dataset record describes 3,513 Dhaka lemon images in 14 labels; an EPPO citrus inspection standard describes black spot and greasy spot separately; ONSSA's 2020 bulletin notes historical HLB reports and control, while an ONSSA representative told Médias24 in May 2025 that HLB had not been detected in Morocco. ONSSA's latest available 2026 phytosanitary bulletin discusses the disease internationally and does not report a Moroccan outbreak. Sources: [Mendeley v5](https://data.mendeley.com/datasets/643f5bbc2t/5), [EPPO Bulletin](https://gd.eppo.int/download/standard/791/pm3-090-1-en.pdf), [ONSSA 2020 bulletin](https://www.onssa.gov.ma/wp-content/uploads/2022/06/BVP-N-2_T1_2020.pdf), [Médias24 / ONSSA statement (May 2025)](https://medias24.com/2025/05/16/greening-des-agrumes-une-menace-preoccupante-pour-la-filiere), [ONSSA bulletin 27 (Jul–Sep 2026)](https://www.onssa.gov.ma/wp-content/uploads/2026/11/BVP-N%C2%B027_T3-2026.pdf).

### Preliminary cross-source probe (not validation)

The Morocco model was run on the 597 Bangladesh images labeled Greening and 221 labeled Healthy. It predicted its tentative matching category for 34.2% of Greening and 42.5% of Healthy images. These are **not accuracy scores**. The Greening-to-Greening-like mapping used for this probe was only a provisional name-based appearance comparison and is now explicitly considered invalid for disease-label merging. Keep this result only as an out-of-country behavior probe. Full per-image output: `data/processed/bdlemonleaf_v5_morocco_model_probe/predictions.csv`; summary: `data/processed/bdlemonleaf_v5_morocco_model_probe/report.json`.

A first controlled training comparison then added 53 Healthy and 25 Greening Bangladesh images to Morocco training, and compared this with an equal-step Morocco-only continuation from the same checkpoint. The Greening mapping is now rejected for disease-label training pending expert evidence; therefore this candidate is archival only and must not be used in the product. On the fixed 113-image Morocco test set, both versions had 93.8% accuracy; macro F1 was 0.938 for Morocco-only and 0.937 for the supplemented candidate. This preliminary result showed no benefit. Full setup/results: `artifacts/morocco-citrus-bd-supplement-v1/comparison.json`.

Source/license: [Mendeley Data, version 5](https://data.mendeley.com/datasets/643f5bbc2t/5), CC BY 4.0. This is Bangladesh lemon data; keep country and source in the manifest and never use it in the Morocco-only evaluation set. The local copy has 14 folders including Sooty Mould; newer version 6 changes the class set and must not be mixed into this manifest.

## Rauf citrus dataset (Pakistan)

The [Mendeley v2 record](https://data.mendeley.com/datasets/3f83gxmv57/2) labels citrus leaf photos as Black Spot, Canker, Greening, Melanose, and Healthy, and fruit photos as Black Spot, Canker, Greening, Scab, and Healthy. Only the broad healthy appearance is a possible concept overlap. The dataset does not have Morocco's greasy-spot-like or California-red-scale-like categories. Its Greening label must not be treated as Moroccan HLB: ONSSA said in 2025 that HLB had not been detected in Morocco, while the local dataset uses a visual "Greening-like" label.

The TensorFlow Datasets export has 594 detached 256×256 leaf images in Black Spot, Canker, Greening, and Healthy, and drops the rare/mixed Melanose files. A literature source describes the leaves as photographed against a homogeneous gray background. License: CC BY 4.0. This is suitable only for a separately tracked pretraining/representation comparison; keep its labels intact, exclude fruit images, and evaluate any candidate only on the fixed Morocco tree split. Sources: [Mendeley v2](https://data.mendeley.com/datasets/3f83gxmv57/2), [TensorFlow Datasets card](https://www.tensorflow.org/datasets/catalog/citrus_leaves), [DiaMOS Plant dataset review](https://www.mdpi.com/2073-4395/11/11/2107).

## Citrus ConvNeXt pretrained model

The model labels are Bacterial Blight, Black Spot, Canker, Dry Leaf, Healthy, Leaf Curl Virus, Sooty Mould, and Spider Mites. Only **Healthy → Apparently healthy** is a possible label match, pending review. It does not have labels for any of the three Morocco symptom categories.

Source/license: [Hugging Face model card](https://huggingface.co/ixrbhii/citrus-disease-convnext), CC BY 4.0. The published score is not a Morocco field-validation result.

## Safe use rule

Do not copy the pretrained model's class names into the Morocco model or pool images under a shared disease label until an expert-approved mapping exists. Preserve the source/country in all data splits. Reserve a Morocco farm/tree-separated evaluation set that is not used for model choice or training.
