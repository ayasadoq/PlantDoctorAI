# Plant Doctor AI — Full Project To‑Do

This checklist turns the current demo into a pilot that Moroccan smallholder farmers can safely try. Work from top to bottom: later phases depend on earlier ones. A model score by itself is not a launch decision.

## Current project snapshot

- [x] Existing Streamlit interface and FastAPI prediction service are present.
- [x] Inspect the bundled model: it has 23 outputs. Correct the README count; the model does not cover citrus.
- [x] Download and document a public Morocco citrus dataset (610 images, four visible categories; CC BY 4.0): <https://data.mendeley.com/datasets/kzt9ksmtn2/1>.
- [x] Audit the citrus archive and repair 22 metadata split-path mismatches in a derived manifest.
- [x] Train a separate experimental citrus visual-category model and save it under `artifacts/morocco-citrus-visual-v1/`.
- [x] Use tree-level separation for that experiment; its test set is still only 113 photos from three trees, so it is preliminary evidence only.
- [ ] Do not present the citrus experiment as a confirmed diagnosis or connect it to farmers until the safety and validation gates below are passed.

## 1. Decide what the first product is

- [x] Make a desk-research recommendation for the first crop and region: citrus symptoms in Fès-Meknès, based on the strongest Morocco-local data currently available. See `PRODUCT_SCOPE.md`.
- [ ] Confirm or change this provisional crop/region choice using public agriculture evidence or a local adviser when available. Farmer interviews are not a prerequisite for continuing this project.
- [ ] Define the first users: smallholder farmers, and whether an agricultural adviser/cooperative will support them.
- [ ] If direct interviews are not possible, use published farmer/agronomy sources and an agricultural adviser or cooperative to review the problem definition before a supervised pilot.
- [ ] Decide what the app promises: photo-based symptom guidance, not a definitive laboratory diagnosis.
- [ ] Define the MVP journey: choose crop → take/upload photo → receive understandable result and confidence/uncertainty → see safe next steps → contact a local expert when uncertain.
- [ ] Choose the pilot area, season, farm partners, number of users, and success measures.
- [ ] Decide the first supported languages with local speakers (likely Moroccan Arabic/Darija and French; assess Standard Arabic and Amazigh needs rather than assuming).
- [ ] Write down the out-of-scope crops, conditions, regions, and advice so the app can say when it cannot help.

**Done when:** farmers and an agricultural partner agree that this first use case is useful and feasible.

## 2. Build a trustworthy data foundation

- [ ] Keep a source register for every dataset: URL, owner, license, download date, crop/region, label method, and permitted use.
- [ ] Confirm that each image may be used for model training and commercial use; keep attribution text where required.
- [x] Find additional public datasets and pretrained models; record their sources, licenses, labels, and suitability in `data/SOURCES.md` and `data/label_mapping.md`.
- [x] Acquire and audit a licensed citrus supplement. BDLemonLeaf v5 is staged separately with source/country labels and an audit; no labels have been merged into the Morocco model.
- [ ] Optionally acquire the 63.87 MiB TensorFlow Datasets leaf-only export of the Rauf citrus set for a controlled pretraining comparison; do not map its disease classes onto Morocco labels or use it for Morocco evaluation.
- [ ] Seek permission and a written data agreement before using private farm, cooperative, university, or government images.
- [ ] Plan a local field-photo collection with partner farms for conditions and regions missing from public sources.
- [ ] Get informed consent from image contributors; explain purpose, storage, sharing, retention, and withdrawal process.
- [ ] Avoid capturing faces, names, precise farm locations, or other unnecessary personal information; remove metadata that could expose them.
- [ ] Create a simple field capture guide: one leaf close-up, whole plant/context photo, both sides if relevant, clear focus, natural light, and no filters.
- [ ] Record useful context with each image: crop/variety if known, plant part, symptom, date/season, general region, growing conditions, and whether an expert confirmed it.
- [ ] Ask qualified local plant-health experts to review labels; mark uncertain labels instead of forcing a guess.
- [ ] Confirm the current official Moroccan HLB status before showing any "greening-like" result; keep that phrase as visual resemblance, not an HLB diagnosis.
- [ ] Separate “what is visible” from “confirmed cause.” Store symptom labels and disease confirmation as different fields.
- [ ] Track healthy leaves, look-alike symptoms, nutrient/water stress, pests, multiple simultaneous conditions, and images that are not plant leaves.
- [ ] Check class balance, image quality, duplicates, near-duplicates, mislabeled photos, and repeated photos of the same plant.
- [ ] Split data by farm/tree/plant and, where possible, by season or region. Never let related photos leak across train, validation, and test sets.
- [ ] Keep raw source files read-only and reproducible; derive cleaned data/manifests with scripts and document every change.
- [ ] Store large/private data outside Git and define backups and access controls.

**Done when:** every training image has traceable permission, context, and a reviewable label, and the final test set represents unseen farms.

## 3. Make the model useful and measure it honestly

- [x] Resolve the model output-count conflict: confirm the bundled file has 23 outputs, and align the README/API/UI warning to that count.
- [ ] Verify the exact 23 class-name order against the original training folder or a saved class-index file; the notebook's training data is no longer present here to check this fully.
- [ ] Decide whether the first product model is the citrus experiment or another model; do not mix labels from incompatible datasets.
- [x] Research a CC BY 4.0 citrus ConvNeXt candidate and document that only its healthy label may overlap with Morocco labels; the other local symptom categories are missing.
- [ ] Download and compare the citrus ConvNeXt candidate if a reliable transfer is available; do not connect it directly to farmer advice.
- [x] Document safe candidate label mappings and prohibit merging classes based on names alone.
- [x] Probe the Morocco model on BDLemonLeaf v5's tentative Healthy and Greening matches; save per-image predictions and document the weak cross-source match as a transfer warning, not an accuracy result.
- [x] Run a controlled Morocco-only vs small Bangladesh-supplement training comparison on the same held-out Morocco trees; no measurable improvement found, so retain the Morocco-only model for now.
- [ ] Write a clear label guide with local experts so similar visible symptoms are consistently labeled.
- [x] Establish a majority-class baseline on the same tree-separated citrus test set; the baseline is 23/113 (20.4%) versus 106/113 (93.8%) for the current experimental model. Keep the small three-tree test limitation prominent.
- [ ] Train on appropriately separated data and preserve an untouched final test set.
- [ ] Report per-class precision/recall, confusion matrix, calibration/uncertainty, and results broken down by farm/region/season—not accuracy alone.
- [ ] Evaluate on new photos from farms not used in development, including different phones, lighting, varieties, and backgrounds.
- [ ] Test failure cases: blurry/dark photos, multiple leaves, wrong crop, non-leaf images, unseen disease, mixed symptoms, and healthy-but-damaged leaves.
- [ ] Add an “uncertain / cannot identify” path. Do not force a disease label when confidence or image quality is inadequate.
- [ ] Compare model predictions with expert assessments; investigate disagreements before release.
- [ ] Ask independent agricultural experts to review the result wording and proposed actions.
- [ ] Define a minimum acceptable performance per important class and a stop/rollback threshold before the pilot.
- [ ] Track model version, training data version, code version, label mapping, and evaluation report together.
- [ ] Decide whether on-device/offline inference is needed and measure model size, memory, speed, and battery use on low-cost phones.
- [ ] Do not claim the experimental ~94% result as expected real-world accuracy; it comes from a small test set of three trees.

**Done when:** independent, farm-separated evidence meets pre-agreed thresholds and experts approve the limitations and guidance.

## 4. Give farmers safe, understandable results

- [ ] Explain results as “the photo looks similar to…” rather than “you have…” until field evidence supports stronger wording.
- [ ] Show uncertainty and photo quality in plain words; include what the model cannot determine.
- [ ] Offer clear next steps that are safe and crop/region/season appropriate, reviewed by Moroccan agronomists.
- [ ] Do not recommend pesticide products, doses, or application schedules without authoritative local review and current label/regulatory checks.
- [ ] Show when to isolate/remove a plant only if expert-reviewed guidance supports that action.
- [ ] Provide an escalation route to a cooperative, extension worker, or qualified local expert for uncertain/high-impact cases.
- [ ] Add a “this may be something else” warning for unsupported crops and conditions.
- [ ] Use simple language, illustrations, and audio/voice support if farmer research shows they help.
- [ ] Test translation with native speakers; review agricultural terms and spoken dialect with actual users.
- [ ] Test with low digital literacy, small screens, weak connections, and older Android phones.

**Done when:** farmers understand what the result means, what it does not mean, and how to get human help.

## 5. Turn the demo into a reliable application

- [x] Make the model path independent of the launch folder and fail clearly at startup if the model is missing or its output count disagrees with the labels.
- [x] Validate uploaded images by actual file format and cap file size/dimensions; reject malformed or oversized files.
- [x] Add a request timeout and display useful upload/API error messages in Streamlit.
- [x] Add image preview/framing guidance and let users replace an unclear image before analysis.
- [x] Add a provisional confidence threshold and an “uncertain” response path in the API/UI; current scores are explicitly labeled uncalibrated. Threshold has not yet been independently validated and must not be treated as a field-ready operating point.
- [x] Return stable response fields with model ID, selected class, internal score, scope, and warning; expose loaded models and class names at `/models`.
- [x] Add a readiness endpoint, structured prediction logs that omit image contents, and user-safe inference errors.
- [x] Remove the development reload flag from the documented local API command.
- [ ] Decide whether to keep Streamlit or build a phone-first web/PWA/mobile client based on farmer testing.
- [ ] Design for poor/intermittent internet: small image uploads, progress feedback, retries, and offline help/content if feasible.
- [ ] Keep advice and reference content versioned separately from model predictions so agronomists can update it safely.
- [ ] Add basic accessibility, readable text, contrast, touch targets, and low-bandwidth behavior.
- [ ] Add privacy notice, consent flow where needed, image retention/deletion rules, and a contact route.
- [ ] Do not require accounts unless the product needs them; minimize personal data collected.

**Done when:** a farmer can complete the journey on a phone, including network and upload failures, without developer intervention.

## 6. Security, privacy, and operations

- [ ] Choose a deployment platform and region that meets cost, availability, and data-protection needs.
- [ ] Keep secrets in a deployment secret store; never commit keys or credentials.
- [x] Document HTTPS deployment requirements, restrict local CORS, set upload/body limits, and add basic in-process prediction rate protection.
- [ ] Scan and validate uploads; process them safely and delete temporary copies on schedule.
- [x] Keep the local demo from writing uploaded images to disk; the UI states that photos are processed by the local service and not saved by the app. A hosted deployment still needs its own storage/retention review.
- [ ] Define who can access data and model artifacts; keep a record of access for sensitive data.
- [ ] Review applicable Moroccan privacy/data-protection obligations with qualified counsel before public launch.
- [ ] Add automated backup and restore instructions for permitted data and service configuration.
- [ ] Monitor service availability, latency, error rate, upload failures, and inference failures without logging sensitive image contents. Structured inference and process logs are in place; hosted monitoring still requires deployment.
- [ ] Define who responds to outages and how model/content releases can be rolled back.
- [ ] Estimate costs per month and per prediction; set usage limits and alerts.
- [x] Write a simple incident plan for data exposure, harmful advice, or a bad model release in `INCIDENT_RESPONSE.md`.

**Done when:** the service can be operated securely, monitored, restored, and rolled back by someone other than its original author.

## 7. Validate with a small, supervised pilot

- [ ] Recruit a small group of farmers through a cooperative/adviser and explain that results are experimental.
- [ ] Obtain consent for any pilot data collection and explain how participants can stop or request deletion.
- [ ] Have an expert available to review uncertain and high-impact results.
- [ ] Measure completion rate, time to result, failure rate, farmer understanding, usefulness, and cases escalated to experts.
- [ ] Record model mistakes and collect corrective labels only with permission and expert review.
- [ ] Ask farmers whether the advice changed a decision and whether that decision helped.
- [ ] Review results weekly with farmers and agronomists; fix usability and safety issues before expanding.
- [ ] Stop the pilot if the model gives dangerous or repeatedly misleading outputs.
- [ ] Publish a transparent pilot summary, including failures, limitations, and who the results apply to.

**Done when:** farmers and experts find the tool understandable and useful, safety issues are handled, and evidence supports expanding the pilot.

## 8. Prepare a public launch and ongoing maintenance

- [ ] Decide who owns the service, model updates, advice content, user support, and ongoing costs.
- [ ] Set a sustainable funding/revenue plan that does not pressure the app to overstate diagnoses.
- [ ] Prepare clear onboarding, help, privacy information, terms, and feedback/support contacts in supported languages.
- [ ] Document setup, dataset preparation, training, evaluation, deployment, rollback, and recovery for a new maintainer.
- [ ] Add versioned release notes and notify users when the model or advice changes materially.
- [ ] Monitor performance drift across crop season, region, devices, and user groups; schedule expert re-evaluation.
- [ ] Retrain only with permitted, checked, expert-reviewed data; keep old versions to compare and roll back.
- [ ] Review user feedback and safety reports regularly and remove unsupported advice promptly.
- [ ] Expand to another crop/region only after data and validation gates are met for that crop/region.
- [ ] Reassess privacy, security, operating costs, and farmer value at regular intervals.

**Done when:** there is a named maintainer, funded operating plan, support route, and repeatable safe update process.

## Recommended order for the next work sessions

1. Confirm or change the provisional citrus/Fès-Meknès scope using available public evidence or a local adviser; interviews are optional.
2. Resolve the 73-versus-23 class mismatch and document exactly what the current app model predicts.
3. Identify a local agricultural partner and define a permitted field-photo/label plan.
4. Get expert review of the four citrus visual categories and agree on safe result wording.
5. Collect permitted, expert-reviewed photos from multiple farms and reserve unseen farms for evaluation.
6. Re-train and evaluate on that stronger dataset; decide whether the model is safe enough for a supervised pilot.
7. Improve the phone experience, uncertainty handling, language, and escalation path.
8. Add production security/monitoring, deploy privately, and run the supervised pilot.
9. Fix issues from the pilot, publish limitations, and only then decide on public launch/expansion.
