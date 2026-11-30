# Dataset sources and status

## Morocco citrus leaf images

- **Dataset:** [A Field-Based Image Dataset of Healthy and Damaged Citrus Leaves](https://data.mendeley.com/datasets/kzt9ksmtn2/1), version 1, DOI `10.17632/kzt9ksmtn2.1`.
- **Citation:** Hamdaoui, W. (2026). Mendeley Data, V1.
- **License:** CC BY 4.0. Preserve attribution and the license with derived dataset artifacts.
- **Origin:** Fès-Meknès region, Morocco.
- **Size and labels:** 610 images across four visually annotated categories: apparently healthy (161), greasy-spot-like symptoms (166), California-red-scale-like signs (157), and greening-like symptoms (126).
- **Actual archive split:** 424 train, 93 validation, 93 test images, matching the dataset page. All 610 images are present and the ZIP passes its integrity check. The CSV has 22 `Relative_Path` entries whose split folders disagree with the archive, although their class and filename resolve to an image. Use the archive directory as the source of truth for split membership.
- **Metadata:** `raw/morocco_citrus_metadata.csv` (downloaded from the dataset record). It includes image, leaf, and tree IDs, class, split path, view, light/weather, time, and symptom severity.
- **Archive:** `raw/morocco_citrus_kzt9ksmtn2_v1.zip` (467 MiB; downloaded and integrity-checked).

### Important limitations

The labels are visual symptom categories; names ending in “-like” are not confirmed pathogen diagnoses. The dataset is small and comes from one region/orchard. It is a useful local pilot and evaluation resource, not by itself evidence that a model is ready for farmer-facing diagnosis. The metadata also reuses some tree IDs across the archive splits (train/validation: 3, train/test: 2, validation/test: 2), so those splits can leak orchard-specific visual information. Use group-aware evaluation by tree, and report the limited number of trees, before drawing conclusions. `scripts/prepare_citrus_dataset.py` extracts the archive and creates a corrected manifest using the archive's split folders.

## Existing model data

The bundled Keras model and training notebook report 23 classes of apple, corn, pepper, potato, and tomato. They do not cover citrus. Keep that model separate from any citrus model until class mapping, preprocessing, and evaluation are explicitly verified.
