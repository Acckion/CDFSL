# Support referenced attributes and discriminative rules

Research design, 2026-10-13. The proposed method asks whether a small support set can establish a common comparison reference, select measurable relative properties, and supply useful evidence beyond a classifier. No new model inference, download, installation, neural training or classification experiment has been performed for this design. The earlier instruction to avoid experiments remains the default until the requested scope is clarified.

## Evidence and working hypothesis

The completed rotating-rule diagnostic obtained 96.2833% for the structured primary and 96.3167% for the identical null ensemble on the reused miniImageNet development pool. It did not demonstrate incremental classification value from the existing computational rule bank. This motivates a different observational basis; it does not establish that missing semantic references caused the failure. See [the completed diagnostic](ROTATING_RULE_AUDIT_DIAGNOSTIC.md).

The working hypothesis is that an explicitly specified object and reference can make a comparison reproducible across support and query. A region must keep its structural identity while the measured attribute varies. Each class pair must share the same localization and measurement policy. A query must not obtain a different, favorable region for each class hypothesis.

Alignment plus relative part attributes is already covered by [Relative Parts, CVPR 2014](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Sandeep_Relative_Parts_Distinctive_2014_CVPR_paper.html). Part identity and class discrimination are jointly supervised in [PartCo, ICML 2026](https://arxiv.org/html/2509.22769v2). Potential research value therefore concerns measurement validity, applicability, and independently assessed incremental utility with scarce support under domain shift. No novelty or causal-rule discovery is established.

## Three separate questions

1. Localization: does the observer locate the intended carrier or structural role? Geometric consistency, an attractive mask, or a repeated feature cluster is insufficient evidence of semantic correctness.
2. Measurement: does the operator respond to the intended property, and remain stable to irrelevant changes? Good overall segmentation overlap does not certify boundary shape or internal texture measurement.
3. Classification: does a support-induced rule improve predictions on other images over controls with the same observer, data and pixel budget? Stable observations and successful support discrimination do not establish this.

A reference may be a whole carrier, its interior and boundary, a surrounding region, or a set of regions and their relations. It need not be a named anatomical part or an exact pixel correspondence. Missing or ambiguous observations yield no rule evidence; missing observation is not proof of biological absence.

## Model roles and decisions

| Model | Proposed role | Verified availability or supervision | Decision and limitation |
| --- | --- | --- | --- |
| DINOv3 ViT-B/16, LVD-1689M | Frozen local descriptors and candidate correspondence | Official generic-image weights and model card | Primary candidate observer; patch descriptors are not calibrated semantic attribute measurements. |
| SAM 2.1 Hiera-B+ | Optional class-agnostic mask proposals | Official checkpoint and automatic mask generation | Proposals only; no automatic semantic naming or guaranteed target-domain localization. |
| MARCO, SPair checkpoint | Optional explicit correspondence comparison | Released DINOv2 ViT-L/14 checkpoint trained on SPair-71k; a separate AP-10k then SPair variant also exists | Secondary correspondence diagnostic, not an assumed medical or satellite part detector. |
| DINOv3 SAT-493M | Satellite-specific observer | Official ViT-L/16 and 7B checkpoints, Maxar RGB pretraining | Separate domain-pretraining arm; different model size and image scale prevent attributing gains solely to rules. |
| SAM 3 | Concept-driven coarse carrier localization | Released concept segmentation model | Possible leaf locator; medical text-only localization cannot be presumed reliable. |
| BiomedParse v1 | Medical semantic localization | Released 2D image-mask-text model | Domain-expert arm after training-source/overlap audit; v2's released 3D weights are not a ready 2D replacement. |
| MedSAM | Box-prompted medical masks | Released medical segmentation weights | Position prompts must be obtained without oracle target masks; training-source overlap remains to be checked. |
| MedSAM3 | Medical concept segmentation | September 2026 arXiv revision reports ISIC training and prompt dependence | Not a clean, universal medical observer by default; do not infer unseen-target transfer from its ISIC results. |
| TorchXRayVision anatomical PSPNet | Lung/heart and other anatomical references | Official released anatomical model | Useful ChestX expert candidate; published anatomy training and disease-detection training are distinct. Specific checkpoint provenance requires verification. |
| RAD-DINO public checkpoint | Chest X-ray dense descriptors | Model card explicitly includes NIH-CXR among training data | Exclude from the strict unseen-ChestX arm; any use must declare target-data pretraining. |
| MedSigLIP | Medical semantic hypotheses or auxiliary representations | Public image-text embedding model | Not a trained relative-attribute meter; domain knowledge and data provenance are extra information. |

Sources and inspected sections are recorded in [the evidence ledger](literature/referenced_attributes_20261013.json). Official claims establish the listed functions and training sources, not performance in this workspace. Public release does not imply a weight is locally downloaded or executable in the existing environment.

## Dataset specific comparison references

| Exact identifier | Reference hypothesis | Measurements to define | Failure that invalidates a rule |
| --- | --- | --- | --- |
| CropDiseases | Whole leaf; interior versus boundary; repeated local regions within the carrier | Regional color distributions relative to leaf-wide distribution, texture organization, scale-normalized geometry | A background mask is called a leaf; a color-selected region is called a disease without validation; a majority region is assumed healthy. Plant species and disease are both possible classification cues. |
| EuroSAT RGB | Coarse region sets, boundaries, repeated textures and spatial organization | Directionality, repetition, connectivity, area fractions and adjacency | Invented subpixel objects or forced object-part homology. RGB-only inputs exclude measurements requiring near infrared. |
| ISIC 2018 Task 3 | Entire lesion, interior, boundary and visible surrounding skin | Color contrast/distribution, silhouette asymmetry and normalized irregularity, texture difference | Border/hair artifacts become references; segmentation smooths the attribute being measured; the surrounding region is assumed clean; oracle localization or overlapping supervised training enters the protocol. |
| ChestX | Left/right lungs and heart as structural references; coarse areas within those structures | Relative shape/proportion, regional image appearance and layout | One side is assumed healthy; image gray level is treated as calibrated physical density; pathology destroys localization; a disease classifier supplies the intended class answer. |

These are measurement hypotheses, not clinical diagnostic criteria or guaranteed differences between benchmark classes. A fixed domain vocabulary supplies prior knowledge; support selects among these references and properties rather than independently discovering their medical meaning.

## Local asset inspection

The four existing indices were read without modifying data, filtering, class mappings, preprocessing or manifests. Two deterministic image headers per dataset were inspected; the listed sizes describe these examples only, not an exhaustive size audit.

| Identifier | Index | Images and classes | Two example headers |
| --- | --- | --- | --- |
| CropDiseases | datasets/CropDiseases/novel.json | 54305 / 38 | RGB, 256 by 256 |
| EuroSAT RGB | datasets/EuroSAT/novel.json | 27000 / 10 | RGB, 64 by 64 |
| ISIC 2018 Task 3 | datasets/ISIC/novel.json | 10015 / 7 | RGB, 600 by 450 |
| ChestX | datasets/ChestX/novel.json | 25848 / 7 | Grayscale, 1024 by 1024 |

Index hashes are in the evidence ledger. This metadata inspection is not a new data validation or forward-pass smoke result. Standard model-sized upsampling does not create new image information. Full-image observer access versus the baseline's crops, resolution, spatial support and number of views must be recorded and controlled. Generic 224-input comparisons and any higher-resolution observation arm must be separated.

In the workspace interpreter, package metadata reported torch 2.5.1+cu124, timm 1.0.15 and huggingface-hub 2.1.1; transformers, sam-2 and dinov3 were not installed under those distribution names. The official DINOv3 implementation lists a newer PyTorch requirement. No baseline environment changes are proposed. A future observer environment must be isolated and reproducibly locked; availability of packages under other names and external weight caches was not exhaustively audited.

## Minimal investigation design

### Observation feasibility

Start with frozen models and measurement definitions; do not train another comparison head. Make a deterministic, small image panel drawn from support assignments in the existing manifests. Reserve its images from any subsequent confirmatory classification evaluation if visual inspection informs development. Record masks, candidate roles, uncertainty and failures for every chosen image, not just favorable examples. Do not change a class-conditioned prompt to rescue a failed example.

Source-validation data set the mask filtering, correspondence acceptance and measurement policies. Target panels provide a report of transfer and failure; they do not select thresholds, checkpoints or properties from target query labels. Target-wide unlabeled fitting is absent from the primary protocol. If manual target localization annotations are later produced, they are extra evaluation annotations, not training inputs or oracle prompts. Without independent masks or keypoints, report qualitative observations rather than IoU or semantic localization accuracy.

Check measurement behavior separately on source cases with known factors or independently annotated structures. For example, changing a carrier's color should change its color measurement while preserving its identity; changing a distractor should not relocate the carrier. Such interventions test an observer, not the earlier proposal to classify images from generic brightness/blur response patterns. Synthetic success is not evidence of target generalization.

A small mask perturbation analysis can report sensitivity of measurements to localization uncertainty, but cannot establish that the underlying mask identifies the right object. If plausible localizations reverse a proposed rule, mark the measurement unreliable rather than choosing the localization that favors the predicted class. Do not add fine semantic names to latent descriptors based only on visual plausibility.

### Rule construction after observation feasibility

An eventual rule has fields: carrier/role, reference, property definition, applicability, class-conditioned support distribution, direction or simple decision function, measurement uncertainty, and independent support audit evidence. Limit the initial grammar to a single measured relation per rule. Avoid a combinatorial search for conjunctions from five support images.

Each fold must derive the shared reference, class prototypes, support-selected properties and rule parameters exclusively from its generation support. Held-out audit images cannot alter the bank, localization policy or CoOp/LoRA adaptation. Query measurements may use the frozen shared reference but cannot move the reference separately for A and B. One-to-one foreground matching is not obligatory; unmatched or unmeasurable cases can abstain.

Keep object validity, attribute validity and rule utility as separate quantities. A confidently found object can support an irrelevant attribute; a stable attribute can support an unhelpful rule. Support pairs and patches are dependent observations, not extra independent labeled images. A matching dictionary learned from all five support images is also label-free data access by the audit path if held-out images contributed to it; exclude those images for a strictly independent audit.

The old four-generation/one-audit rotation is a possible reference protocol, not an approved new experiment or a tuned choice for this bank. All folding, null aggregation, fusion calibration, rule grammar and model versions must be fixed before the new classification run. Hold the measured outputs fixed across audit variants to isolate verification from changes in observation.

### Classification controls

Use the same manifests and support/query assignments for every comparison; reset all episode adaptation. Preserve the imported baseline, which contains CoOp, LoRA and SDR. Record the actual active SDR setting. Frozen CLIP mechanism checks remain distinct from the eventual joint CoOp+LoRA result.

Compare the baseline, an identical no-rule cross-fit ensemble, a source-calibrated baseline plus global observer features, a simple classifier on the same regional measurements, rule generation without independent audit, and rule generation with audit. A shuffled-reference control preserves observed properties while breaking the declared relationship; it does not automatically preserve all marginal distributions and must be interpreted accordingly. All augmented controls get the same observer checkpoint, pixels, views, auxiliary masks and source data.

Report coverage/abstention and errors alongside overall accuracy. No cherry-picked high-confidence subset can replace the full classifier result. Any threshold or fusion scale requires source-validation selection, never target query-label selection. Keep per-episode predictions, correction/harm counts and paired differences; the prior 80-episode reused validation pool is development evidence, not fresh confirmation.

Use a prespecified fresh source split for method validation before any broad target claim. miniImageNet class labels can help train comparison and rule-selection behavior, but do not provide medical-part or attribute ground truth. Additional independent anatomy, relative-property or domain supervision requires a separate declared setting. Changing to four specialized pretrained experts changes the prior knowledge budget and cannot be silently combined with the common-observer study.

## Execution boundary and reporting

This design specifies no executable sweep, selected target hyperparameters or performance promise. The first executable phase, if authorized, should contain only a bounded data/forward smoke and a small observation panel. Freeze explicit image counts, memory/time limits, download size and model version before that phase; do not launch broad extraction or source training under an unspecified budget. Stop and diagnose failure instead of substituting missing weights, images, oracle prompts or another observer.

Every future run must archive command, config, seeds, Git commit and dirty code snapshot, input/data/weight hashes, environment, native and model resolution, prompt construction, measurements, applicability, predictions, failures, runtime and memory. Raw images, weights, caches and logs remain outside Git. Small curated summaries may be versioned. No claim of successful matching, attribute validity or improved query classification exists for this proposal yet.

## Subsequent authorized observation pilot

On 2026-10-14 the user authorized the small DINOv3 plus SAM 2.1 observation experiment. Its fixed protocol, actual model provenance, independently replayed results and visual failures are recorded in [OBSERVER_REFERENCE_PILOT.md](OBSERVER_REFERENCE_PILOT.md). That separate study does not train the proposed rule classifier and does not establish query accuracy gains. The design-only statements above describe this document's original 2026-10-13 state.
