# FaceForensics++ Detector Evaluation

## Objective

Evaluate visual deepfake detection performance and investigate
whether face cropping and threshold calibration improve
classification accuracy.

## Dataset

- FaceForensics++.
- Compression: c40.
- Manipulation method: Deepfakes.
- Original experimental subset: 20 genuine and 20 manipulated videos.
- Official test subset: 20 genuine and 20 manipulated videos.
- Official test subset selected from 10 related video pairs.
- No audio input required.
- All 40 official test videos passed preliminary readability checks.

The original experimental subset contained 16 official training
videos and four official validation videos.

The new test subset was selected from the official test split.
The training-data provenance of all pretrained detectors has not
been independently established.

## Original Subset Results

| Method | Accuracy | Recall | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|
| V2 full frame | 50.00% | 100.00% | 0.00% | 54.75% |
| V2 face crop | 55.00% | 25.00% | 85.00% | 53.25% |
| V2 calibrated full frame | 47.50% | 55.00% | 40.00% | 54.75% |
| V2 calibrated face crop | 55.00% | 15.00% | 95.00% | 53.25% |

## Official Test Subset Results

| Detector | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| NPR | 50.00% | 0.00% | 0.00% | 100.00% | 0.00% | 43.25% |
| V2 full frame | 50.00% | 50.00% | 100.00% | 0.00% | 66.67% | 57.75% |
| V2 face crop | 52.50% | 100.00% | 5.00% | 100.00% | 9.52% | 48.00% |
| Xception-c40 | Pending | Pending | Pending | Pending | Pending | Pending |

## Evaluation Protocol

- Video-level classification.
- 20 sampled frames per video.
- Fixed decision threshold of 0.5 for official test evaluation.
- CUDA inference.
- NVIDIA GeForce RTX 4060 Laptop GPU.
- Genuine label: 0.
- Manipulated label: 1.

## Findings

NPR classified every official test video as genuine.

Deepfake V2 full-frame inference classified every official test
video as manipulated.

Face cropping reduced false positives but correctly detected
only one of the 20 manipulated videos.

Grouped threshold calibration did not substantially improve
classification performance on the original subset.

## Limitations

- Small experimental sample.
- Only one FaceForensics++ manipulation method evaluated.
- Only c40 compression evaluated.
- Potential pretrained-model domain mismatch.
- Pretrained detector training-data provenance is not fully verified.
- Frame-level readability checks are not a full corruption scan.
- Audio-dependent detection was excluded from this visual-only test.
- Protection effectiveness cannot be established from unreliable
  detector scores alone.

## Pending Experiment

Evaluate the FaceForensics++ Xception-c40 checkpoint on the
same official test subset once the checkpoint is available.

## Conclusion

The visual detector evaluation pipeline is operational.
However, the tested detectors have not demonstrated reliable
classification on the selected FaceForensics++ test subset.
The Xception experiment is intended to investigate whether
a dataset-matched detector improves performance.

## Experimental Evidence

See the accompanying CSV files and official test figures.
