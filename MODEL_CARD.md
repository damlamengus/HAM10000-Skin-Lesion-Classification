# Model Card — HAM10000 Skin Lesion Classification

## 1. Model Information

| Property | Description |
|---|---|
| Model name | ResNet-18 |
| Version | 1.0.0 |
| Developer | Damla Mengüş |
| Institution | Marmara University |
| Dataset | HAM10000 |
| Framework | PyTorch |
| Architecture | ImageNet-pretrained ResNet-18 |
| Input | RGB dermatoscopic image |
| Input size | 224 × 224 |
| Output | Seven lesion class probabilities |
| Model size | 42.72 MiB |
| Random seed | 42 |
| Deployment | FastAPI and Docker configuration |
| Explainability | Grad-CAM |
| Calibration | Temperature Scaling |

## 2. Intended Use

This model was developed for academic research
and educational purposes within a biomedical
data analysis and artificial intelligence project.

The model classifies dermatoscopic images into
seven skin lesion categories.

The model is NOT a diagnostic tool.

**Bu model bir tanı aracı değildir.**

It must not be used as a replacement for
dermatologists, clinical examinations, biopsy,
histopathological assessment, or professional
medical decision-making.

The melanoma threshold is experimental and
has not been clinically validated.

## 3. Classification Labels

| Label | Description |
|---|---|
| akiec | Actinic keratoses and intraepithelial carcinoma |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

## 4. Dataset

The HAM10000 dataset contains 10,015
dermatoscopic images representing 7,470
unique lesions.

### Class Distribution

| Class | Images |
|---|---:|
| akiec | 327 |
| bcc | 514 |
| bkl | 1099 |
| df | 115 |
| mel | 1113 |
| nv | 6705 |
| vasc | 142 |
| Total | 10015 |

The dataset is substantially imbalanced,
with melanocytic nevi representing the
majority class.

### Dataset Splitting

A lesion-level stratified splitting strategy
was applied to prevent images of the same
lesion from appearing in different subsets.

| Subset | Images | Unique lesions |
|---|---:|---:|
| Training | 6981 | 5229 |
| Validation | 1532 | 1120 |
| Test | 1502 | 1121 |
| Total | 10015 | 7470 |

No lesion-level overlap was detected
between the three subsets.

Patient identifiers were unavailable.
Therefore, patient-level independence
could not be verified.

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Backbone | ResNet-18 |
| Pretraining | ImageNet |
| Image size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 20 |
| Best epoch | 19 |
| Optimizer | AdamW |
| Initial learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Dropout | 0.3 |
| Loss | Weighted Cross-Entropy |
| Scheduler | ReduceLROnPlateau |
| Early stopping patience | 5 |
| Model selection metric | Validation Macro-F1 |
| Training hardware | NVIDIA Tesla T4 |

Training augmentations included horizontal
flipping, vertical flipping, and random
rotation up to 15 degrees.

Class weights were calculated exclusively
from the training subset.

ImageNet normalization was applied.

## 6. Validation Performance

| Metric | Value |
|---|---:|
| Accuracy | 0.8381 |
| Balanced Accuracy | 0.7347 |
| Macro Precision | 0.7473 |
| Macro Recall | 0.7347 |
| Macro F1 | 0.7382 |
| Melanoma Sensitivity (argmax) | 0.7110 |
| Melanoma Specificity (argmax) | 0.9485 |

The deployment model was selected based
on validation performance and its
image-only input requirements before
independent test evaluation.

## 7. Independent Test Performance

The independent test subset contains
1,502 images from 1,121 unique lesions.

| Metric | Score | 95% Bootstrap CI |
|---|---:|---|
| Accuracy | 0.8129 | [0.7887, 0.8358] |
| Balanced Accuracy | 0.7161 | [0.6681, 0.7717] |
| Macro F1 | 0.7020 | [0.6559, 0.7470] |
| Calibrated Melanoma ROC-AUC | 0.9163 | [0.8905, 0.9406] |
| Calibrated Melanoma AP | 0.6300 | [0.5290, 0.7261] |
| Melanoma Sensitivity (Youden) | 0.8323 | [0.7606, 0.9000] |
| Melanoma Specificity (Youden) | 0.8172 | [0.7903, 0.8440] |
| Melanoma Brier Score | 0.0684 | [0.0570, 0.0800] |

Confidence intervals were estimated using
1,000 lesion-level cluster bootstrap
iterations with replacement.

These intervals quantify test-sample
uncertainty for the fixed trained model,
not variability across repeated training runs.

### Class-wise Test Performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| akiec | 0.6111 | 0.6346 | 0.6226 | 52 |
| bcc | 0.6667 | 0.7887 | 0.7226 | 71 |
| bkl | 0.6755 | 0.6108 | 0.6415 | 167 |
| df | 0.6111 | 0.5500 | 0.5789 | 20 |
| mel | 0.5476 | 0.6886 | 0.6101 | 167 |
| nv | 0.9200 | 0.8825 | 0.9009 | 1004 |
| vasc | 0.8182 | 0.8571 | 0.8372 | 21 |

Class-wise metrics are based on multiclass
argmax predictions.

## 8. Probability Calibration

Temperature Scaling was fitted exclusively
on the validation subset.

Temperature: 1.7629219054443814

| Metric | Before | After |
|---|---:|---:|
| Melanoma Brier Score | 0.0755 | 0.0684 |
| Melanoma ECE | 0.0633 | 0.0378 |
| Multiclass NLL | 0.6027 | 0.4895 |
| Melanoma ROC-AUC | 0.9180 | 0.9163 |

Calibration improved probability reliability
according to the reported Brier score,
ECE and negative log-likelihood.

## 9. Experimental Melanoma Threshold

The threshold was selected using Youden's J
statistic on the validation subset and
subsequently fixed for test evaluation.

Threshold: 0.14847207069396973

| Metric | Threshold 0.50 | Youden Threshold |
|---|---:|---:|
| Sensitivity | 0.6048 | 0.8323 |
| Specificity | 0.9408 | 0.8172 |
| PPV | 0.5611 | 0.3629 |
| NPV | 0.9501 | 0.9750 |
| True Positive | 101 | 139 |
| False Negative | 66 | 28 |
| False Positive | 79 | 244 |
| True Negative | 1256 | 1091 |

The experimental threshold improves
sensitivity at the cost of specificity.

It is not a clinically validated
screening or diagnostic threshold.

Binary threshold decisions must be
distinguished from multiclass argmax
predictions.

## 10. Demographic Subgroup Evaluation

### Age Groups

| Age | Images | Macro F1 | Melanoma Sensitivity | Melanoma ROC-AUC |
|---|---:|---:|---:|---:|
| 0-39 | 290 | 0.6385 | 0.6667 | 0.8253 |
| 40-59 | 671 | 0.7027 | 0.8696 | 0.9471 |
| 60+ | 532 | 0.7041 | 0.8500 | 0.9125 |
| Unknown | 9 | 0.9286 | N/A | N/A |

### Sex Groups

| Sex | Images | Macro F1 | Melanoma Sensitivity | Melanoma ROC-AUC |
|---|---:|---:|---:|---:|
| Female | 694 | 0.7513 | 0.8143 | 0.9231 |
| Male | 796 | 0.6802 | 0.8454 | 0.9112 |
| Unknown | 12 | 0.9286 | N/A | N/A |

Melanoma sensitivity is calculated using
the fixed validation-derived Youden threshold.

ROC-AUC values use calibrated probabilities.

Subgroup Macro-F1 is calculated over classes
present in the corresponding subgroup.

The youngest age group contains only
21 melanoma images and four lesion classes.

Unknown age and sex groups contain no
melanoma images. Their melanoma sensitivity
and ROC-AUC cannot be estimated.

Observed subgroup differences do not
establish demographic fairness or unfairness.

## 11. Comparison with Hybrid Model

A second architecture combined ResNet-18
image embeddings with age, sex and
anatomical localization metadata.

| Metric | ResNet-18 | Hybrid ResNet-18 + MLP |
|---|---:|---:|
| Validation Macro F1 | 0.7382 | 0.7007 |
| Test Accuracy | 0.8129 | 0.8089 |
| Test Balanced Accuracy | 0.7161 | 0.7545 |
| Test Macro F1 | 0.7020 | 0.7288 |
| Calibrated Melanoma ROC-AUC | 0.9163 | 0.9116 |
| Melanoma Sensitivity (Youden) | 0.8323 | 0.9162 |
| Melanoma Specificity (Youden) | 0.8172 | 0.7131 |

The paired bootstrap confidence interval
for the Macro-F1 difference included zero.

The hybrid model achieved higher melanoma
sensitivity and lower specificity at its
own validation-derived threshold.

Differences cannot be attributed exclusively
to metadata because the classifier
architectures and decision thresholds differ.

No multiple-comparison correction was applied.

## 12. Data Leakage Investigation

A separate random image-level split
experiment was conducted using only
the development dataset.

| Property | Result |
|---|---:|
| Overlapping lesions | 551 |
| Leaked validation images | 594 |
| Validation lesion leakage | 38.40% |
| Validation image leakage | 38.77% |
| Macro F1 - overlapping lesions | 0.7851 |
| Macro F1 - non-overlapping lesions | 0.6913 |

The independent test subset was excluded
from this experiment.

Differences in class distributions and
classifier dropout configurations limit
causal interpretation of this comparison.

## 13. Explainability

Grad-CAM is implemented using the final
ResNet-18 residual block.

Ten independent test lesion examples
were selected:

- Three correctly classified melanoma images
- Three incorrectly classified melanoma images
- Two correctly classified non-melanoma images
- Two incorrectly classified non-melanoma images

The API generates a Grad-CAM overlay
for the predicted class.

Grad-CAM indicates regions associated
with the model's class score.

It does not establish clinical reasoning,
causal explanations or lesion segmentation.

Visual assessment of potential shortcuts,
including hair, rulers and image borders,
must be documented separately.

## 14. API Deployment

The prediction service provides:

- GET /
- GET /health
- POST /predict
- Swagger documentation at /docs

The API returns:

- Predicted class
- Seven calibrated class probabilities
- Experimental melanoma threshold result
- Grad-CAM PNG encoded as Base64
- Inference time
- Research-use disclaimer

### Software Verification

| Test | Result |
|---|---|
| API integration checks | 18/18 passed |
| Automated pytest tests | 16/16 passed |
| Pytest execution time | 9.36 seconds |
| Model SHA256 verification | Passed |
| Notebook-API probability difference | 5.96e-08 |
| Single-request processing time | 939.49 ms |
| Single-request total latency | 971.45 ms |
| Grad-CAM dimensions | 224 × 224 |

These results were obtained in the
Colab CPU API environment.

Latency values represent one example
request rather than a systematic benchmark.

### Docker and Continuous Integration Verification

Docker deployment and GitHub Actions verification were successfully completed on December 28, 2026.

| Verification | Result |
|---|---|
| Remote model download | Passed |
| SHA256 weight verification | Passed |
| Docker Compose validation | Passed |
| Docker image build | Passed |
| API container startup | Passed |
| API health check | Passed |
| Docker pytest tests | 16/16 passed |
| Docker pytest execution time | 3.10 seconds |
| Docker image build time | 91 seconds |
| GitHub Actions total duration | 124 seconds |

All automated tests passed successfully inside the Docker environment.

The pytest execution produced 14 dependency deprecation warnings, with no test failures.

GitHub Actions workflow: Docker Build and API Tests

Workflow run: #1

Commit: 44f97ca

Model release: v1.0.0.

## 15. Ethical Considerations and Limitations

- The model is not clinically validated.
- External dataset validation was not performed.
- The dataset has substantial class imbalance.
- Some lesion classes have limited test support.
- Patient-level independence cannot be verified.
- Performance may vary across imaging devices.
- Generalization across populations is unknown.
- Skin-tone fairness was not evaluated.
- Age and sex subgroup estimates have limitations.
- Calibration may degrade under distribution shift.
- Grad-CAM explanations are not clinical evidence.
- The API cannot verify that an image is dermatoscopic.
- Out-of-distribution detection is not implemented.
- The model may produce confident incorrect predictions.
- The experimental threshold may generate false positives.
- Overfitting was observed during model training.
- Repeated training across multiple seeds was not performed.

The service must not be used for
autonomous medical decisions.

## 16. Reproducibility

The project includes:

- Fixed random seed
- Lesion-level split CSV
- Data exploration notebook
- Model training notebook
- Model evaluation results
- Model configuration JSON
- SHA256 weight verification
- FastAPI implementation
- Docker configuration
- Automated pytest tests
- GitHub Actions workflow

Model weights are intended to be
distributed through GitHub Releases
rather than committed directly to
the source repository.

Repository:

https://github.com/damlamengus/HAM10000-Skin-Lesion-Classification

## 17. Dataset Reference

Tschandl, P., Rosendahl, C., & Kittler, H. (2018).

The HAM10000 dataset, a large collection of
multi-source dermatoscopic images of common
pigmented skin lesions.

Scientific Data, 5, 180161.

https://doi.org/10.1038/sdata.2018.161

---

**Research and education only.**

**This model is not a diagnostic tool.**

**Bu model bir tanı aracı değildir.**
