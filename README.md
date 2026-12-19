# TaintedPixels-Web

Experimental reproduction of TaintedPixels for proactive
video protection and deepfake detection.

## Implemented Components

- Video protection pipeline
- Spatial perturbation allocation
- Motion-adaptive scaling
- Visibility loss
- MuseTalk paired manipulation experiments
- Deepfake detector evaluation
- Visual quality evaluation
- Component ablation experiments
- Web interface

## Experimental Status

Partial experimental reproduction completed.
Downstream protection effectiveness remains unverified.


## FaceForensics++ Detector Evaluation

Additional experiments investigate NPR and Deepfake V2,
face cropping, threshold calibration, and detector performance
on an official FaceForensics++ test subset.

See [Detector Evaluation Results](docs/experimental_results/detector_improvement/DETECTOR_EVALUATION.md).

Xception-c40 evaluation is complete: 57.50% accuracy,
100% recall, 15% specificity and 64.00% ROC-AUC
on the 40-video official FF++ test subset.
The adapted evaluation uses OpenCV Haar face detection.
