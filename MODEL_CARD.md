# Experimental Model Card

## Legacy bundled model

- **Model ID:** `plant-doctor-bundled-23-class-v1`
- **Artifact:** `my_plant_modelv3.keras`
- **Purpose:** Demonstration classification across 23 apple, corn, pepper, potato, and tomato categories.
- **Coverage:** No citrus coverage.
- **Known limitation:** Exact class-name/order correspondence is not verified against surviving training folders or a class-index artifact.
- **Allowed use:** Local technical demo only. It is not a validated diagnosis or treatment system.

## Morocco citrus visual-category model

- **Model ID:** `morocco-citrus-visual-v1`
- **Artifact:** `artifacts/morocco-citrus-visual-v1/best.keras`
- **Dataset:** 610-image, four-category Morocco citrus dataset from Fès-Meknès.
- **Evaluation:** 113 photos from three held-out trees.
- **Reported test accuracy:** 93.8%; macro F1 93.8%.
- **Majority baseline:** 20.4%.
- **Per-class evidence:** Available in `artifacts/morocco-citrus-visual-v1/evaluation.json`.
- **Status:** Preliminary research model, not field validated or pilot approved.

## Intended meaning

The citrus model predicts a resemblance to one of four visual symptom categories:

- Apparently healthy
- California red scale-like signs
- Greasy spot-like symptoms
- Greening-like symptoms

“Greening-like” means only a visual resemblance. It must not be presented as confirmed HLB or any confirmed pathogen diagnosis.

## Uncertainty behavior

The API exposes `uncertain: true` when the uncalibrated score is below the configured threshold or too close to the next class. The Streamlit UI presents these results as unable to confirm, with a request to replace the photo or seek expert help.

The default threshold is `0.80`, but it is a conservative product guard and is not yet a clinically or statistically validated operating point.

## Stop conditions

Do not advance to farmer use when independent farm-separated performance is missing, a qualified local expert has not approved labels and wording, or unsafe/misleading outputs are observed. Repeated dangerous recommendations or a bad model release require rollback.
