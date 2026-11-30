# Plant Doctor AI — First Pilot Scope (Proposed)

## Plain-language decision

Start with **citrus leaf symptom guidance for smallholder farmers in Fès-Meknès, Morocco**. Treat this as a desk-research recommendation, not a farmer-validated final decision.

Why this is the best first experiment available in this project:

- The project has a Morocco-collected citrus dataset from Fès-Meknès: 610 photos and four visible categories. It is small, but it is the strongest local starting point currently in the workspace.
- We trained a separate citrus visual-category baseline on it. Its reported test score was about 94% on 113 photos from three held-out trees. That is useful for deciding what to investigate next, not evidence of farm-wide reliability.
- The existing app model has 23 outputs and covers apple, corn, pepper, potato, and tomato. It has no citrus classes, despite the README saying 73 classes.
- A citrus-specific pretrained model is available under CC BY 4.0. It recognizes eight orange/lemon categories and reports 99.5% on 425 held-out images from the same data sources it trained on. Of our four Morocco labels, only “apparently healthy” has a possible equivalent; the model does not cover greening, greasy spot, or California red scale, and has no demonstrated validation on our Fès-Meknès images. It cannot replace the local model directly.
- A downloadable 38-class pretrained PlantVillage model includes many crops, but its model card reports 99.17% accuracy on PlantVillage and only 16% correct-and-confident results on a 25-image field/web-photo check. Its authors warn that results on controlled leaf photos do not transfer reliably to farm photos. It is useful as a benchmark candidate, not a ready-made Moroccan diagnosis service.

## Who it is for

Smallholder citrus farmers in Fès-Meknès who want help understanding visible leaf symptoms from a phone photo. The first version should be usable with support from an agricultural adviser or cooperative when the result is uncertain.

## What the first version does

1. User chooses citrus and takes/uploads a clear leaf photo.
2. The app checks that the image can be read and gives simple photo-taking guidance when it cannot.
3. The model returns one of the dataset's four visual categories, or “I can’t tell from this photo.”
4. The app describes the result as a visual match, explains uncertainty, and offers a path to a qualified local adviser.

The model categories are: apparently healthy, greasy spot-like symptoms, greening-like symptoms, and California red scale-like signs. They describe how a photo looks; they do not prove the cause of a plant problem.

**Greening safety note:** Do not present the "greening-like" category as HLB. ONSSA told Moroccan media in May 2025 that HLB had not been detected in Morocco. An older ONSSA bulletin refers to historical reports and says the disease was kept under control, so current official status should be confirmed with ONSSA or a plant-health expert before any HLB-specific product wording. This app can only report visual resemblance; leaf appearance cannot confirm the pathogen.

## What the first version does not do

- It does not cover all Moroccan fruits and vegetables.
- It does not diagnose non-citrus crops, nutrient deficiencies, irrigation problems, or any condition outside its four labels.
- It does not prescribe pesticides, doses, or treatment schedules.
- It does not claim to confirm a disease or replace an agronomist/lab diagnosis.
- It does not use a broad pretrained model's class list to imply reliable field coverage.

## Language and access recommendation

Design for low-cost phones, low bandwidth, simple wording, and clear photo instructions. Start the interface in French and Arabic only if translations can be reviewed by local agricultural speakers; assess Darija terms separately instead of assuming literal translations will be understood. Keep the architecture ready to add Amazigh language support after review.

## Evidence and confidence limits

- The Morocco citrus source describes 610 images acquired in Fès-Meknès and manually annotated by a domain expert; it is CC BY 4.0: <https://data.mendeley.com/datasets/kzt9ksmtn2/1>.
- Our citrus test has only 113 images and three trees. Its reported accuracy is therefore too uncertain for public farmer advice.
- Broad PlantVillage classifiers are a poor shortcut for field readiness. A model card for a 38-class Apache-2.0 model reports 99.17% accuracy on its PlantVillage test split but a 16% correct-and-confident pass rate on a 25-image real-world check: <https://huggingface.co/neghani/plantvillage-mobilenetv2>.
- A citrus-specific alternative is <https://huggingface.co/ixrbhii/citrus-disease-convnext> (CC BY 4.0): its eight labels only overlap with our Morocco set on a possible “healthy” equivalent. It does not classify the local greening-like, greasy-spot-like, or red-scale-like categories. Its strong held-out score is on its own source datasets, not an independent Morocco field set.
- The candidate was identified and reviewed, but is not saved locally yet. Its 99 MB weight file transferred at about 35 KB/s, so the partial download was stopped and removed instead of leaving a broken artifact.
- An additional public citrus image set has 759 images across six labels, but is heavily imbalanced and its labels differ from the local Moroccan dataset: <https://huggingface.co/datasets/Project-AgML/citrus_fruit_leaf_disease_classification>.
- A Bangladesh lemon supplement is now staged locally: Version 5 has 3,513 images across 14 labels and is CC BY 4.0. It may help explore training, but it is not Moroccan data and its disease/pest/deficiency labels must be reviewed before combining: <https://data.mendeley.com/datasets/643f5bbc2t/5>.
- PlantDoc offers natural-background images across 28 classes, but its published split is small and has duplicate/differently labeled examples. It is a possible training/evaluation source only after auditing its original data and reuse terms: <https://galilai-group.github.io/stable-datasets/datasets/plantdoc/>.
- Candidate label matches for external citrus sources are recorded in [`data/label_mapping.md`](data/label_mapping.md); no non-Morocco image is currently merged into the trained dataset.

## Decision still needed

This is the best-supported scope from the available files and online evidence. The user should confirm whether to proceed with the citrus pilot before we reorganize the app around it. If farmer or adviser interviews are not possible, keep this recommendation provisional and use public agriculture information, expert-reviewed public material, and a carefully supervised pilot to validate it.
