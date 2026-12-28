# A3-9B-R Comparison Tables
**Status:** `A3_9B_R_CONSTRUCTION_VERIFIED`  
**Spec SHA-256:** `bba2901308a3b7e27aa07fb7df084aa729e5505efe14fbb071a5919c63336c4b`  
**Receipt:** `receipts/A3_9B_R_CONSTRUCTION_RECEIPT.json`
## 1. Corrected chance-relative nuisance audit of unchanged A3-9B
Balanced accuracy and NLL are compared to exact chance (`balanced accuracy = 0.5`, `NLL = ln2 = 0.693147`), independently of speaker-rule accuracy. Support = in-sample MLE probabilities; LOBO = leave-one-block-out Laplace `(c1+0.5)/(c0+c1+1)`. Material chance deviation flag = `|LOBO balanced accuracy - 0.5| >= 0.05 OR LOBO NLL <= ln2 - 0.02`. Sentence/intensity cues are unintended nuisance; speaker-derived cues are listed separately.

### 1.1 A3-9B 20-block primary supports — source_train
| q | cue | N / blocks | E0/E1 support | categories min–max | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL | LOBO flag |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 0.0 | same_sentence | 160 / 20 | 80/80 | 24–136 | 0.525 | 0.691 | 0.525 | 0.692 | False |
| 0.0 | same_intensity | 160 / 20 | 80/80 | 70–90 | 0.512 | 0.693 | 0.512 | 0.694 | False |
| 0.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 5–85 | 0.550 | 0.669 | 0.544 | 0.675 | False |
| 0.0 | sentence_pair | 160 / 20 | 80/80 | 1–34 | 0.794 | 0.331 | 0.756 | 0.553 | True |
| 0.0 | intensity_pair | 160 / 20 | 80/80 | 1–89 | 0.600 | 0.603 | 0.594 | 0.648 | True |
| 0.0 | video_sentence | 160 / 20 | 80/80 | 2–42 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_sentence | 160 / 20 | 80/80 | 8–60 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | video_intensity | 160 / 20 | 80/80 | 10–126 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_intensity | 160 / 20 | 80/80 | 10–106 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | same_sentence | 160 / 20 | 80/80 | 24–136 | 0.525 | 0.691 | 0.525 | 0.692 | False |
| 0.1 | same_intensity | 160 / 20 | 80/80 | 70–90 | 0.512 | 0.693 | 0.512 | 0.694 | False |
| 0.1 | same_sentence_and_intensity | 160 / 20 | 80/80 | 5–85 | 0.550 | 0.669 | 0.544 | 0.675 | False |
| 0.1 | sentence_pair | 160 / 20 | 80/80 | 1–34 | 0.787 | 0.334 | 0.738 | 0.563 | True |
| 0.1 | intensity_pair | 160 / 20 | 80/80 | 1–89 | 0.588 | 0.628 | 0.581 | 0.674 | True |
| 0.1 | video_sentence | 160 / 20 | 80/80 | 2–42 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_sentence | 160 / 20 | 80/80 | 8–60 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | video_intensity | 160 / 20 | 80/80 | 10–126 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_intensity | 160 / 20 | 80/80 | 10–106 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | same_sentence | 160 / 20 | 80/80 | 25–135 | 0.531 | 0.689 | 0.531 | 0.691 | False |
| 0.25 | same_intensity | 160 / 20 | 80/80 | 70–90 | 0.512 | 0.693 | 0.512 | 0.694 | False |
| 0.25 | same_sentence_and_intensity | 160 / 20 | 80/80 | 6–84 | 0.556 | 0.664 | 0.550 | 0.670 | True |
| 0.25 | sentence_pair | 160 / 20 | 80/80 | 1–34 | 0.769 | 0.359 | 0.669 | 0.604 | True |
| 0.25 | intensity_pair | 160 / 20 | 80/80 | 1–89 | 0.575 | 0.649 | 0.544 | 0.707 | False |
| 0.25 | video_sentence | 160 / 20 | 80/80 | 2–42 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_sentence | 160 / 20 | 80/80 | 8–60 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | video_intensity | 160 / 20 | 80/80 | 10–126 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_intensity | 160 / 20 | 80/80 | 10–106 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | same_sentence | 160 / 20 | 80/80 | 25–135 | 0.519 | 0.692 | 0.519 | 0.693 | False |
| 0.5 | same_intensity | 160 / 20 | 80/80 | 69–91 | 0.519 | 0.692 | 0.519 | 0.694 | False |
| 0.5 | same_sentence_and_intensity | 160 / 20 | 80/80 | 6–85 | 0.531 | 0.690 | 0.519 | 0.712 | False |
| 0.5 | sentence_pair | 160 / 20 | 80/80 | 1–30 | 0.738 | 0.408 | 0.625 | 0.667 | True |
| 0.5 | intensity_pair | 160 / 20 | 80/80 | 1–89 | 0.562 | 0.656 | 0.512 | 0.712 | False |
| 0.5 | video_sentence | 160 / 20 | 80/80 | 2–42 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_sentence | 160 / 20 | 80/80 | 8–60 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | video_intensity | 160 / 20 | 80/80 | 10–126 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_intensity | 160 / 20 | 80/80 | 10–106 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | same_sentence | 160 / 20 | 80/80 | 26–134 | 0.525 | 0.691 | 0.525 | 0.693 | False |
| 1.0 | same_intensity | 160 / 20 | 80/80 | 66–94 | 0.525 | 0.692 | 0.525 | 0.693 | False |
| 1.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 10–84 | 0.537 | 0.690 | 0.537 | 0.703 | False |
| 1.0 | sentence_pair | 160 / 20 | 80/80 | 1–29 | 0.719 | 0.413 | 0.519 | 0.700 | False |
| 1.0 | intensity_pair | 160 / 20 | 80/80 | 1–89 | 0.550 | 0.674 | 0.487 | 0.723 | False |
| 1.0 | video_sentence | 160 / 20 | 80/80 | 2–42 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_sentence | 160 / 20 | 80/80 | 8–60 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | video_intensity | 160 / 20 | 80/80 | 10–126 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_intensity | 160 / 20 | 80/80 | 10–106 | 0.500 | 0.693 | 0.500 | 0.693 | False |

### 1.2 A3-9B 20-block primary supports — source_select
| q | cue | N / blocks | E0/E1 support | categories min–max | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL | LOBO flag |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 0.0 | same_sentence | 160 / 20 | 80/80 | 15–145 | 0.506 | 0.693 | 0.481 | 0.696 | False |
| 0.0 | same_intensity | 160 / 20 | 80/80 | 64–96 | 0.500 | 0.693 | 0.463 | 0.694 | False |
| 0.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 3–93 | 0.531 | 0.679 | 0.531 | 0.689 | False |
| 0.0 | sentence_pair | 160 / 20 | 80/80 | 1–26 | 0.869 | 0.257 | 0.781 | 0.527 | True |
| 0.0 | intensity_pair | 160 / 20 | 80/80 | 1–95 | 0.588 | 0.616 | 0.550 | 0.661 | True |
| 0.0 | video_sentence | 160 / 20 | 80/80 | 6–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | video_intensity | 160 / 20 | 80/80 | 8–130 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_intensity | 160 / 20 | 80/80 | 10–112 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | same_sentence | 160 / 20 | 80/80 | 15–145 | 0.506 | 0.693 | 0.481 | 0.696 | False |
| 0.1 | same_intensity | 160 / 20 | 80/80 | 64–96 | 0.500 | 0.693 | 0.463 | 0.694 | False |
| 0.1 | same_sentence_and_intensity | 160 / 20 | 80/80 | 3–93 | 0.531 | 0.679 | 0.531 | 0.689 | False |
| 0.1 | sentence_pair | 160 / 20 | 80/80 | 1–26 | 0.806 | 0.342 | 0.681 | 0.635 | True |
| 0.1 | intensity_pair | 160 / 20 | 80/80 | 1–95 | 0.588 | 0.616 | 0.550 | 0.661 | True |
| 0.1 | video_sentence | 160 / 20 | 80/80 | 6–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | video_intensity | 160 / 20 | 80/80 | 8–130 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_intensity | 160 / 20 | 80/80 | 10–112 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | same_sentence | 160 / 20 | 80/80 | 19–141 | 0.506 | 0.693 | 0.456 | 0.699 | False |
| 0.25 | same_intensity | 160 / 20 | 80/80 | 63–97 | 0.506 | 0.693 | 0.481 | 0.694 | False |
| 0.25 | same_sentence_and_intensity | 160 / 20 | 80/80 | 6–91 | 0.512 | 0.691 | 0.425 | 0.705 | True |
| 0.25 | sentence_pair | 160 / 20 | 80/80 | 1–25 | 0.812 | 0.328 | 0.669 | 0.635 | True |
| 0.25 | intensity_pair | 160 / 20 | 80/80 | 1–96 | 0.562 | 0.642 | 0.488 | 0.714 | False |
| 0.25 | video_sentence | 160 / 20 | 80/80 | 6–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | video_intensity | 160 / 20 | 80/80 | 8–130 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_intensity | 160 / 20 | 80/80 | 10–112 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | same_sentence | 160 / 20 | 80/80 | 20–140 | 0.500 | 0.693 | 0.463 | 0.695 | False |
| 0.5 | same_intensity | 160 / 20 | 80/80 | 60–100 | 0.500 | 0.693 | 0.438 | 0.696 | True |
| 0.5 | same_sentence_and_intensity | 160 / 20 | 80/80 | 8–92 | 0.525 | 0.690 | 0.475 | 0.707 | False |
| 0.5 | sentence_pair | 160 / 20 | 80/80 | 1–21 | 0.794 | 0.328 | 0.594 | 0.658 | True |
| 0.5 | intensity_pair | 160 / 20 | 80/80 | 1–96 | 0.562 | 0.645 | 0.500 | 0.701 | False |
| 0.5 | video_sentence | 160 / 20 | 80/80 | 6–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | video_intensity | 160 / 20 | 80/80 | 8–130 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_intensity | 160 / 20 | 80/80 | 10–112 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | same_sentence | 160 / 20 | 80/80 | 23–137 | 0.506 | 0.693 | 0.463 | 0.697 | False |
| 1.0 | same_intensity | 160 / 20 | 80/80 | 59–101 | 0.506 | 0.693 | 0.463 | 0.695 | False |
| 1.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 11–89 | 0.562 | 0.678 | 0.562 | 0.695 | True |
| 1.0 | sentence_pair | 160 / 20 | 80/80 | 1–20 | 0.756 | 0.381 | 0.525 | 0.762 | False |
| 1.0 | intensity_pair | 160 / 20 | 80/80 | 1–96 | 0.556 | 0.663 | 0.506 | 0.728 | False |
| 1.0 | video_sentence | 160 / 20 | 80/80 | 6–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | video_intensity | 160 / 20 | 80/80 | 8–130 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_intensity | 160 / 20 | 80/80 | 10–112 | 0.500 | 0.693 | 0.500 | 0.693 | False |

### 1.3 A3-9B 20-block primary supports — source_assess
| q | cue | N / blocks | E0/E1 support | categories min–max | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL | LOBO flag |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 0.0 | same_sentence | 160 / 20 | 80/80 | 14–146 | 0.525 | 0.689 | 0.525 | 0.693 | False |
| 0.0 | same_intensity | 160 / 20 | 80/80 | 63–97 | 0.531 | 0.691 | 0.531 | 0.692 | False |
| 0.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 2–95 | 0.581 | 0.666 | 0.581 | 0.678 | True |
| 0.0 | sentence_pair | 160 / 20 | 80/80 | 1–25 | 0.881 | 0.233 | 0.831 | 0.487 | True |
| 0.0 | intensity_pair | 160 / 20 | 80/80 | 1–96 | 0.613 | 0.603 | 0.606 | 0.640 | True |
| 0.0 | video_sentence | 160 / 20 | 80/80 | 6–40 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_sentence | 160 / 20 | 80/80 | 6–56 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | video_intensity | 160 / 20 | 80/80 | 6–134 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_intensity | 160 / 20 | 80/80 | 10–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | same_sentence | 160 / 20 | 80/80 | 11–149 | 0.519 | 0.690 | 0.519 | 0.694 | False |
| 0.1 | same_intensity | 160 / 20 | 80/80 | 65–95 | 0.519 | 0.692 | 0.519 | 0.693 | False |
| 0.1 | same_sentence_and_intensity | 160 / 20 | 80/80 | 2–93 | 0.562 | 0.671 | 0.562 | 0.684 | True |
| 0.1 | sentence_pair | 160 / 20 | 80/80 | 1–23 | 0.856 | 0.277 | 0.756 | 0.557 | True |
| 0.1 | intensity_pair | 160 / 20 | 80/80 | 1–94 | 0.588 | 0.634 | 0.581 | 0.668 | True |
| 0.1 | video_sentence | 160 / 20 | 80/80 | 6–40 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_sentence | 160 / 20 | 80/80 | 6–56 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | video_intensity | 160 / 20 | 80/80 | 6–134 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_intensity | 160 / 20 | 80/80 | 10–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | same_sentence | 160 / 20 | 80/80 | 17–143 | 0.531 | 0.688 | 0.531 | 0.691 | False |
| 0.25 | same_intensity | 160 / 20 | 80/80 | 63–97 | 0.544 | 0.689 | 0.544 | 0.690 | False |
| 0.25 | same_sentence_and_intensity | 160 / 20 | 80/80 | 4–93 | 0.600 | 0.662 | 0.600 | 0.679 | True |
| 0.25 | sentence_pair | 160 / 20 | 80/80 | 1–24 | 0.800 | 0.334 | 0.688 | 0.628 | True |
| 0.25 | intensity_pair | 160 / 20 | 80/80 | 1–96 | 0.625 | 0.599 | 0.619 | 0.634 | True |
| 0.25 | video_sentence | 160 / 20 | 80/80 | 6–40 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_sentence | 160 / 20 | 80/80 | 6–56 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | video_intensity | 160 / 20 | 80/80 | 6–134 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_intensity | 160 / 20 | 80/80 | 10–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | same_sentence | 160 / 20 | 80/80 | 17–143 | 0.519 | 0.691 | 0.519 | 0.694 | False |
| 0.5 | same_intensity | 160 / 20 | 80/80 | 64–96 | 0.512 | 0.693 | 0.488 | 0.695 | False |
| 0.5 | same_sentence_and_intensity | 160 / 20 | 80/80 | 8–88 | 0.525 | 0.686 | 0.450 | 0.705 | True |
| 0.5 | sentence_pair | 160 / 20 | 80/80 | 1–21 | 0.769 | 0.386 | 0.575 | 0.726 | True |
| 0.5 | intensity_pair | 160 / 20 | 80/80 | 1–94 | 0.537 | 0.657 | 0.456 | 0.709 | False |
| 0.5 | video_sentence | 160 / 20 | 80/80 | 6–40 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_sentence | 160 / 20 | 80/80 | 6–56 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | video_intensity | 160 / 20 | 80/80 | 6–134 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_intensity | 160 / 20 | 80/80 | 10–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | same_sentence | 160 / 20 | 80/80 | 20–140 | 0.550 | 0.681 | 0.550 | 0.686 | True |
| 1.0 | same_intensity | 160 / 20 | 80/80 | 64–96 | 0.537 | 0.690 | 0.537 | 0.693 | False |
| 1.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 8–84 | 0.550 | 0.678 | 0.519 | 0.695 | False |
| 1.0 | sentence_pair | 160 / 20 | 80/80 | 1–18 | 0.744 | 0.443 | 0.562 | 0.759 | True |
| 1.0 | intensity_pair | 160 / 20 | 80/80 | 1–93 | 0.575 | 0.642 | 0.556 | 0.690 | True |
| 1.0 | video_sentence | 160 / 20 | 80/80 | 6–40 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_sentence | 160 / 20 | 80/80 | 6–56 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | video_intensity | 160 / 20 | 80/80 | 6–134 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_intensity | 160 / 20 | 80/80 | 10–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |

### 1.4 A3-9B 20-block primary supports — development_assess
| q | cue | N / blocks | E0/E1 support | categories min–max | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL | LOBO flag |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| 0.0 | same_sentence | 160 / 20 | 80/80 | 14–146 | 0.525 | 0.689 | 0.525 | 0.695 | False |
| 0.0 | same_intensity | 160 / 20 | 80/80 | 72–88 | 0.512 | 0.693 | 0.500 | 0.695 | False |
| 0.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 4–84 | 0.588 | 0.646 | 0.588 | 0.661 | True |
| 0.0 | sentence_pair | 160 / 20 | 80/80 | 1–28 | 0.838 | 0.287 | 0.756 | 0.554 | True |
| 0.0 | intensity_pair | 160 / 20 | 80/80 | 1–85 | 0.613 | 0.589 | 0.588 | 0.638 | True |
| 0.0 | video_sentence | 160 / 20 | 80/80 | 2–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | video_intensity | 160 / 20 | 80/80 | 8–122 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.0 | audio_intensity | 160 / 20 | 80/80 | 6–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | same_sentence | 160 / 20 | 80/80 | 14–146 | 0.525 | 0.689 | 0.525 | 0.695 | False |
| 0.1 | same_intensity | 160 / 20 | 80/80 | 72–88 | 0.512 | 0.693 | 0.500 | 0.695 | False |
| 0.1 | same_sentence_and_intensity | 160 / 20 | 80/80 | 4–84 | 0.588 | 0.646 | 0.588 | 0.661 | True |
| 0.1 | sentence_pair | 160 / 20 | 80/80 | 1–27 | 0.812 | 0.321 | 0.731 | 0.573 | True |
| 0.1 | intensity_pair | 160 / 20 | 80/80 | 1–85 | 0.613 | 0.589 | 0.588 | 0.638 | True |
| 0.1 | video_sentence | 160 / 20 | 80/80 | 2–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | video_intensity | 160 / 20 | 80/80 | 8–122 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.1 | audio_intensity | 160 / 20 | 80/80 | 6–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | same_sentence | 160 / 20 | 80/80 | 14–146 | 0.513 | 0.692 | 0.500 | 0.698 | False |
| 0.25 | same_intensity | 160 / 20 | 80/80 | 73–87 | 0.506 | 0.693 | 0.463 | 0.695 | False |
| 0.25 | same_sentence_and_intensity | 160 / 20 | 80/80 | 5–82 | 0.581 | 0.648 | 0.581 | 0.661 | True |
| 0.25 | sentence_pair | 160 / 20 | 80/80 | 1–28 | 0.806 | 0.336 | 0.669 | 0.616 | True |
| 0.25 | intensity_pair | 160 / 20 | 80/80 | 1–84 | 0.594 | 0.621 | 0.556 | 0.675 | True |
| 0.25 | video_sentence | 160 / 20 | 80/80 | 2–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | video_intensity | 160 / 20 | 80/80 | 8–122 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.25 | audio_intensity | 160 / 20 | 80/80 | 6–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | same_sentence | 160 / 20 | 80/80 | 19–141 | 0.519 | 0.691 | 0.519 | 0.697 | False |
| 0.5 | same_intensity | 160 / 20 | 80/80 | 70–90 | 0.512 | 0.693 | 0.500 | 0.695 | False |
| 0.5 | same_sentence_and_intensity | 160 / 20 | 80/80 | 9–81 | 0.569 | 0.674 | 0.569 | 0.689 | True |
| 0.5 | sentence_pair | 160 / 20 | 80/80 | 1–24 | 0.762 | 0.397 | 0.625 | 0.690 | True |
| 0.5 | intensity_pair | 160 / 20 | 80/80 | 1–86 | 0.613 | 0.591 | 0.606 | 0.630 | True |
| 0.5 | video_sentence | 160 / 20 | 80/80 | 2–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | video_intensity | 160 / 20 | 80/80 | 8–122 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 0.5 | audio_intensity | 160 / 20 | 80/80 | 6–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | same_sentence | 160 / 20 | 80/80 | 19–141 | 0.506 | 0.693 | 0.481 | 0.697 | False |
| 1.0 | same_intensity | 160 / 20 | 80/80 | 75–85 | 0.506 | 0.693 | 0.475 | 0.695 | False |
| 1.0 | same_sentence_and_intensity | 160 / 20 | 80/80 | 7–73 | 0.512 | 0.692 | 0.450 | 0.702 | False |
| 1.0 | sentence_pair | 160 / 20 | 80/80 | 1–24 | 0.713 | 0.446 | 0.506 | 0.744 | False |
| 1.0 | intensity_pair | 160 / 20 | 80/80 | 1–82 | 0.544 | 0.665 | 0.494 | 0.693 | False |
| 1.0 | video_sentence | 160 / 20 | 80/80 | 2–38 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_sentence | 160 / 20 | 80/80 | 6–52 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | video_intensity | 160 / 20 | 80/80 | 8–122 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| 1.0 | audio_intensity | 160 / 20 | 80/80 | 6–110 | 0.500 | 0.693 | 0.500 | 0.693 | False |

### 1.5 A3-9B common balanced evaluation (87 blocks / 1,392 rows) — all 20-block vs common-eval separation
| group | cue | N / blocks | E0/E1 support | categories min–max | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL | LOBO flag |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| sentence_intensity_nuisance | audio_intensity | 1392 / 87 | 696/696 | 52–1132 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| sentence_intensity_nuisance | audio_sentence | 1392 / 87 | 696/696 | 88–288 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| sentence_intensity_nuisance | intensity_pair | 1392 / 87 | 696/696 | 3–953 | 0.540 | 0.676 | 0.538 | 0.683 | False |
| sentence_intensity_nuisance | same_intensity | 1392 / 87 | 696/696 | 421–971 | 0.501 | 0.693 | 0.481 | 0.693 | False |
| sentence_intensity_nuisance | same_sentence | 1392 / 87 | 696/696 | 150–1242 | 0.516 | 0.692 | 0.516 | 0.692 | False |
| sentence_intensity_nuisance | same_sentence_and_intensity | 1392 / 87 | 696/696 | 59–880 | 0.531 | 0.687 | 0.531 | 0.689 | False |
| sentence_intensity_nuisance | sentence_pair | 1392 / 87 | 696/696 | 1–103 | 0.651 | 0.617 | 0.603 | 0.688 | True |
| sentence_intensity_nuisance | video_intensity | 1392 / 87 | 696/696 | 60–1140 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| sentence_intensity_nuisance | video_sentence | 1392 / 87 | 696/696 | 84–260 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| speaker_derived | audio_speaker | 1392 / 87 | 696/696 | 72–120 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| speaker_derived | same_speaker | 1392 / 87 | 696/696 | 696–696 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| speaker_derived | speaker_pair | 1392 / 87 | 696/696 | 4–60 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| speaker_derived | video_speaker | 1392 / 87 | 696/696 | 72–120 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| recording_identity_nuisance | audio_clip | 1392 / 87 | 696/696 | 4–4 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| recording_identity_nuisance | video_clip | 1392 / 87 | 696/696 | 4–4 | 0.500 | 0.693 | 0.500 | 0.693 | False |
| construction_diagnostic | block_id | 1392 / 87 | 696/696 | 16–16 | 0.500 | 0.693 | 0.500 | 0.693 | False |

### 1.6 Speaker-derived cues (kept separate from unintended nuisance cues)
A3-9B primary 20-block `source_train` speaker-derived metrics (chance-referenced):

| q | cue | support bal. acc | support NLL | LOBO bal. acc | LOBO NLL |
|---:|---|---:|---:|---:|---:|
| 0.0 | same_speaker | 1.000 | 0.000 | 1.000 | 0.007 |
| 0.0 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |
| 0.0 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 0.0 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 0.1 | same_speaker | 0.900 | 0.325 | 0.900 | 0.389 |
| 0.1 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |
| 0.1 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 0.1 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 0.25 | same_speaker | 0.750 | 0.562 | 0.750 | 0.617 |
| 0.25 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |
| 0.25 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 0.25 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 0.5 | same_speaker | 0.500 | 0.693 | 0.000 | 0.746 |
| 0.5 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |
| 0.5 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 0.5 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 1.0 | same_speaker | 1.000 | 0.000 | 1.000 | 0.007 |
| 1.0 | speaker_pair | 1.000 | 0.000 | 0.500 | 0.693 |
| 1.0 | video_speaker | 0.500 | 0.693 | 0.500 | 0.693 |
| 1.0 | audio_speaker | 0.500 | 0.693 | 0.500 | 0.693 |

Speaker-derived deviations from chance across all 4 roles × 5 q × 4 cues: **34/80**; these reflect the intentional E–S dependence (at q≠0.5, speaker-rule/cue predicts E) and are not counted as unintended nuisance. A3-9B XX 20-block sentence/intensity cue deviations count: **36**; full XX audit metrics are in the public receipt (`nuisance_audit_a3_9b_xx_20block`).
Material sentence/intensity nuisance deviations in A3-9B primary 20-block supports (all 4 roles):
- source_train q=0.0: `intensity_pair` (LOBO bal 0.594, NLL 0.648), `sentence_pair` (LOBO bal 0.756, NLL 0.553)
- source_train q=0.1: `intensity_pair` (LOBO bal 0.581, NLL 0.674), `sentence_pair` (LOBO bal 0.738, NLL 0.563)
- source_train q=0.25: `same_sentence_and_intensity` (LOBO bal 0.550, NLL 0.670), `sentence_pair` (LOBO bal 0.669, NLL 0.604)
- source_train q=0.5: `sentence_pair` (LOBO bal 0.625, NLL 0.667)
- source_select q=0.0: `intensity_pair` (LOBO bal 0.550, NLL 0.661), `sentence_pair` (LOBO bal 0.781, NLL 0.527)
- source_select q=0.1: `intensity_pair` (LOBO bal 0.550, NLL 0.661), `sentence_pair` (LOBO bal 0.681, NLL 0.635)
- source_select q=0.25: `same_sentence_and_intensity` (LOBO bal 0.425, NLL 0.705), `sentence_pair` (LOBO bal 0.669, NLL 0.635)
- source_select q=0.5: `same_intensity` (LOBO bal 0.438, NLL 0.696), `sentence_pair` (LOBO bal 0.594, NLL 0.658)
- source_select q=1.0: `same_sentence_and_intensity` (LOBO bal 0.562, NLL 0.695)
- source_assess q=0.0: `intensity_pair` (LOBO bal 0.606, NLL 0.640), `same_sentence_and_intensity` (LOBO bal 0.581, NLL 0.678), `sentence_pair` (LOBO bal 0.831, NLL 0.487)
- source_assess q=0.1: `intensity_pair` (LOBO bal 0.581, NLL 0.668), `same_sentence_and_intensity` (LOBO bal 0.562, NLL 0.684), `sentence_pair` (LOBO bal 0.756, NLL 0.557)
- source_assess q=0.25: `intensity_pair` (LOBO bal 0.619, NLL 0.634), `same_sentence_and_intensity` (LOBO bal 0.600, NLL 0.679), `sentence_pair` (LOBO bal 0.688, NLL 0.628)
- source_assess q=0.5: `same_sentence_and_intensity` (LOBO bal 0.450, NLL 0.705), `sentence_pair` (LOBO bal 0.575, NLL 0.726)
- source_assess q=1.0: `intensity_pair` (LOBO bal 0.556, NLL 0.690), `same_sentence` (LOBO bal 0.550, NLL 0.686), `sentence_pair` (LOBO bal 0.562, NLL 0.759)
- development_assess q=0.0: `intensity_pair` (LOBO bal 0.588, NLL 0.638), `same_sentence_and_intensity` (LOBO bal 0.588, NLL 0.661), `sentence_pair` (LOBO bal 0.756, NLL 0.554)
- development_assess q=0.1: `intensity_pair` (LOBO bal 0.588, NLL 0.638), `same_sentence_and_intensity` (LOBO bal 0.588, NLL 0.661), `sentence_pair` (LOBO bal 0.731, NLL 0.573)
- development_assess q=0.25: `intensity_pair` (LOBO bal 0.556, NLL 0.675), `same_sentence_and_intensity` (LOBO bal 0.581, NLL 0.661), `sentence_pair` (LOBO bal 0.669, NLL 0.616)
- development_assess q=0.5: `intensity_pair` (LOBO bal 0.606, NLL 0.630), `same_sentence_and_intensity` (LOBO bal 0.569, NLL 0.689), `sentence_pair` (LOBO bal 0.625, NLL 0.690)

Common-evaluation material sentence/intensity deviations: `sentence_pair` (LOBO bal 0.603, NLL 0.688).

## 2. Block construction comparison by design and frozen role
| Design | Role | Blocks achieved | Lower bound | Upper bound | LP bound | Capacity UB | MILP status | MILP incumbent | MILP dual (valid tight?) | Gap | Proven optimal | Eligible clips | Used / leftover | Speakers covered | Emotions covered | Speaker blocks min–max | Distinct speaker pairs | Max/pair | Emotion pairs | Max/emotion pair | Same-sentence blocks |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| historical_all6 | source_train | 273 | 273 | 273 | 278.5000 | — | optimal | 273 | 273.0000 (False) | — | True | 2357 | 2184/173 | 43/43 | 6/6 | 8–16 | 190 | 4 | 15 | 28 | — |
| historical_all6 | source_select | 60 | 60 | 60 | 62.5000 | — | optimal | 60 | 60.0000 (False) | — | True | 536 | 480/56 | 10/10 | 6/6 | 10–16 | 30 | 8 | 15 | 7 | — |
| historical_all6 | source_assess | 65 | 65 | 65 | 66.2500 | — | optimal | 65 | 65.0000 (False) | — | True | 562 | 520/42 | 10/10 | 6/6 | 11–16 | 29 | 5 | 14 | 9 | — |
| historical_all6 | development_assess | 87 | 87 | 87 | 89.2500 | — | optimal | 87 | 87.0000 (False) | — | True | 752 | 696/56 | 14/14 | 6/6 | 9–15 | 45 | 6 | 15 | 15 | — |
| xx_only | source_train | 221 | 221 | 221 | 225.2500 | — | optimal | 221 | 221.0000 (False) | — | True | 1945 | 1768/177 | 43/43 | 6/6 | 7–13 | 188 | 4 | 15 | 34 | — |
| xx_only | source_select | 49 | 49 | 49 | 50.2500 | — | optimal | 49 | 49.0000 (False) | — | True | 435 | 392/43 | 10/10 | 6/6 | 7–13 | 28 | 5 | 15 | 5 | — |
| xx_only | source_assess | 54 | 54 | 54 | 55.0000 | — | optimal | 54 | 54.0000 (False) | — | True | 467 | 432/35 | 10/10 | 6/6 | 9–14 | 35 | 3 | 14 | 7 | — |
| xx_only | development_assess | 72 | 72 | 72 | 73.0000 | — | optimal | 72 | 72.0000 (False) | — | True | 624 | 576/48 | 14/14 | 6/6 | 7–13 | 43 | 4 | 14 | 10 | — |
| unrestricted_intensity_slot_sentence | source_train | 227 | 227 | 294.0000 | — | 294 | time_limit | 99 | 1322.0000 (False) | 12.3535 | False | 2357 | 1816/541 | 43/43 | 6/6 | 6–13 | 202 | 3 | 15 | 20 | 15 |
| unrestricted_intensity_slot_sentence | source_select | 50 | 50 | 60.0000 | 66.5000 | 67 | time_limit | 47 | 60.0000 (True) | 0.2766 | False | 536 | 400/136 | 10/10 | 6/6 | 8–13 | 31 | 3 | 15 | 8 | 3 |
| unrestricted_intensity_slot_sentence | source_assess | 54 | 54 | 65.0000 | 69.8750 | 70 | time_limit | 49 | 65.0000 (True) | 0.3265 | False | 562 | 432/130 | 10/10 | 6/6 | 9–12 | 32 | 4 | 15 | 6 | 4 |
| unrestricted_intensity_slot_sentence | development_assess | 72 | 72 | 88.0000 | 93.5000 | 94 | time_limit | 63 | 88.0000 (True) | 0.3968 | False | 752 | 576/176 | 14/14 | 6/6 | 6–13 | 50 | 5 | 15 | 9 | 4 |
| xx_slot_sentence | source_train | 176 | 176 | 243.0000 | — | 243 | time_limit | 92 | 1038.0000 (False) | 10.2826 | False | 1945 | 1408/537 | 43/43 | 6/6 | 5–11 | 164 | 3 | 15 | 17 | 0 |
| xx_slot_sentence | source_select | 37 | 37 | 43.0000 | 51.5624 | 54 | time_limit | 37 | 43.0000 (True) | 0.1622 | False | 435 | 296/139 | 10/10 | 6/6 | 5–11 | 24 | 5 | 15 | 6 | 0 |
| xx_slot_sentence | source_assess | 42 | 42 | 49.0000 | 56.6250 | 58 | time_limit | 41 | 49.0000 (True) | 0.1951 | False | 467 | 336/131 | 10/10 | 6/6 | 6–11 | 25 | 5 | 12 | 8 | 0 |
| xx_slot_sentence | development_assess | 58 | 58 | 69.0000 | 75.7500 | 78 | time_limit | 17 | 69.0000 (True) | 3.0588 | False | 624 | 464/160 | 14/14 | 6/6 | 5–12 | 39 | 4 | 15 | 10 | 0 |

MILP status/bounds: `historical_all6` and `xx_only` are proven optimal by MILP (gap 0); the two slot-fixed sentence designs are resource-capacity MILPs run with 10 s (large source_train 8 s) time limits; reported achieved lower bound is from MILP feasible/incumbent or independent scarcity-greedy/local-search, reported upper bound is the tighter valid bound among LP relaxation (where computed), valid tight MILP dual bound, and clip-count capacity bound (`eligible//8`); `optimality_proven=false` where the MILP did not close. No relaxation is hidden. All block manifests pass validity checks.
Explicit infeasibility notes:
- `non_xx_same_intensity`: A3-9B strict same-intensity: only XX has feasible blocks (221/49/54/72); HI/LO/MD zero.
- `slot_sentence_training_q_grid`: {"historical_all6": {"B_train_multiple20": 260, "excluded_remainder_blocks": 13, "feasible_training": true, "source_train_pool_blocks": 273}, "unrestricted_intensity_slot_sentence": {"B_train_multiple20": 220, "excluded_remainder_blocks": 7, "feasible_training": true, "source_train_pool_blocks": 227}, "xx_only": {"B_train_multiple20": 220, "excluded_remainder_blocks": 1, "feasible_training": true, "source_train_pool_blocks": 221}, "xx_slot_sentence": {"B_train_multiple20": 160, "excluded_remainder_blocks": 16, "feasible_training": true, "source_train_pool_blocks": 176}}
- `strict_all_eight_same_sentence`: A3-9B unchanged: only sentence IEO has nonzero blocks (31/8/7/9); all other sentence tokens 0; strict all8 same sentence is not among slot-sentence designs.
- `xx_slot_sentence_A_equals_B`: Under XX intensity each cell-sentence clip count is 1 (all 1945/435/467/624 records unique cell-sentence), so a block with video sentence A == audio sentence B would require two distinct XX recordings of same sentence in each cell: zero right-hand-side feasibility, excluded explicitly; only A != B variables exist (0 same-sentence variables).

## 3. Scalable exact training manifests (source_train q-grid)
| Design | Pool blocks | B_train | Excluded | N=8B rows | q-grid divisible | Identical recordings | Assignment hashes unique | All-seed nested/manifest checks |
|---|---:|---:|---:|---:|---|---|---:|---|
| historical_all6 | 273 | 260 | 13 | 2080 | True | True | 5 | True |
| xx_only | 221 | 220 | 1 | 1760 | True | True | 5 | True |
| unrestricted_intensity_slot_sentence | 227 | 220 | 7 | 1760 | True | True | 5 | True |
| xx_slot_sentence | 176 | 160 | 16 | 1280 | True | True | 5 | True |

### 3.1 Per-design, per-seed imbalance minimization (achieved speaker/emotion TV; max abs proportion diff)
| Design | Seed | Initial obj | Achieved obj | Max speaker TV | Max emotion TV | Max abs speaker diff | Max abs emotion diff | Assignment SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| historical_all6 | 42 | 2.0030 | 0.5573 | 0.1538 | 0.0192 | 0.0256 | 0.0107 | `8fe4770177f2d49b328432a8b39af2a882a54b7b98728d2e47c25c69806bf7e7` |
| historical_all6 | 1027 | 1.8726 | 0.5462 | 0.1538 | 0.0235 | 0.0192 | 0.0128 | `a0605f48f4bc87537ef58a398c93297ae4b610d08c86e2ecb319ccf383ce5366` |
| historical_all6 | 3407 | 2.2402 | 0.5376 | 0.1474 | 0.0214 | 0.0192 | 0.0128 | `81894df9a2d46a59a65b490dc21f51fcf65c0627890787d186feb6dbf2a99566` |
| historical_all6 | 67 | 2.0103 | 0.5479 | 0.1645 | 0.0192 | 0.0235 | 0.0154 | `caffc74dfea886cca9e7695cf635a1bfd425beb45be5a9c0e2981992825cd63c` |
| historical_all6 | 666 | 1.9897 | 0.5432 | 0.1538 | 0.0214 | 0.0214 | 0.0128 | `ba0e732239ce5522e6ede844273151173e872cb65a490439955218400b493647` |
| xx_only | 42 | 2.2611 | 0.5399 | 0.1162 | 0.0303 | 0.0303 | 0.0177 | `5e0758b4ee71755f12e6c6b16d0ec64099ba9e1aac4aebbe24957d43c2afbae3` |
| xx_only | 1027 | 2.1399 | 0.5283 | 0.1136 | 0.0253 | 0.0278 | 0.0152 | `6c85fa8da0a5830b55910c4c832f9ff915ccb81f96694dc5fcffb5d9e19569d7` |
| xx_only | 3407 | 2.1247 | 0.5293 | 0.1086 | 0.0354 | 0.0227 | 0.0328 | `caee61613fdcdc6bb0eedfdefa2d09b10acdc77e67e09396170286a811d8870d` |
| xx_only | 67 | 2.2394 | 0.5227 | 0.1061 | 0.0354 | 0.0278 | 0.0278 | `64a22ea9edb48e152e904fc39e10c8d4e5fd2cfdec2907fc228bf44854714072` |
| xx_only | 666 | 1.7505 | 0.5308 | 0.1162 | 0.0227 | 0.0278 | 0.0152 | `1079941b1e9dfe1099705b761ea4c8ccdc80b8f4bf2ff901e32c54b864a2e7fa` |
| unrestricted_intensity_slot_sentence | 42 | 2.1439 | 0.5798 | 0.1338 | 0.0253 | 0.0278 | 0.0152 | `f6d011a0a5e8d1b8f7b035c260d811774f9bd8ea5de56754e2ddd0070c676e8c` |
| unrestricted_intensity_slot_sentence | 1027 | 2.1525 | 0.5525 | 0.1111 | 0.0253 | 0.0303 | 0.0152 | `9feb24492839149f25d02803b4e928f40029683073e7cfe3412d4efd0b4cc26e` |
| unrestricted_intensity_slot_sentence | 3407 | 2.2293 | 0.5677 | 0.1061 | 0.0303 | 0.0328 | 0.0152 | `790f60a9b4b188b185212807bf6ed50774d5a5fb700a6a26a6ebc2d8f48b7571` |
| unrestricted_intensity_slot_sentence | 67 | 1.9889 | 0.5434 | 0.0955 | 0.0354 | 0.0278 | 0.0253 | `66f049df008726529925093c463867f2abe4658f9aad1b920dd89594093b7a56` |
| unrestricted_intensity_slot_sentence | 666 | 2.0510 | 0.5444 | 0.1111 | 0.0253 | 0.0278 | 0.0152 | `27a03facd3cf2d134f25ade6d9916ec02bdec51f085b1fa75955cad613678354` |
| xx_slot_sentence | 42 | 2.3292 | 0.8674 | 0.2639 | 0.0417 | 0.0292 | 0.0208 | `58fc69533ff161e57c9e218265c6d90bb79a12330d5cc408e6f87f7ed46095fb` |
| xx_slot_sentence | 1027 | 2.7361 | 0.8757 | 0.2639 | 0.0417 | 0.0278 | 0.0208 | `94c9982079f896e96c98bd7d87247517458dc5e6d0f6c389ee828fb406159034` |
| xx_slot_sentence | 3407 | 2.6035 | 0.8736 | 0.2604 | 0.0417 | 0.0278 | 0.0208 | `e0af766a8da1cbf9ff45ff1e23a163b1815a8d5f027a2ccc29711285e7dbda67` |
| xx_slot_sentence | 67 | 2.5979 | 0.8618 | 0.2674 | 0.0451 | 0.0278 | 0.0243 | `16d49d2bb69ad48c3d9c2aa841424ea2765bcb4d385b7e5356b7cb0aac4dc7d4` |
| xx_slot_sentence | 666 | 2.5493 | 0.9194 | 0.2674 | 0.0417 | 0.0278 | 0.0208 | `a779951e76123dd9a0c2a081391b7cf5e8aca7c82b0c2687528048a7951799c9` |

### 3.2 Per-design, per-q achieved imbalance (seed 42; all seeds in receipt)
| Design | q | conflict/agreement blocks | speaker TV | emotion TV | speaker max abs | emotion max abs |
|---|---:|---|---:|---:|---:|---:|
| historical_all6 | 0.1 | 26/234 | 0.1538 | 0.0192 | 0.0192 | 0.0107 |
| historical_all6 | 0.25 | 65/195 | 0.0718 | 0.0077 | 0.0179 | 0.0051 |
| historical_all6 | 0.5 | 130/130 | 0.0423 | 0.0115 | 0.0038 | 0.0077 |
| historical_all6 | 0.75 | 195/65 | 0.0744 | 0.0077 | 0.0205 | 0.0051 |
| historical_all6 | 0.9 | 234/26 | 0.1496 | 0.0192 | 0.0256 | 0.0107 |
| xx_only | 0.1 | 22/198 | 0.0934 | 0.0303 | 0.0227 | 0.0177 |
| xx_only | 0.25 | 55/165 | 0.0848 | 0.0152 | 0.0121 | 0.0091 |
| xx_only | 0.5 | 110/110 | 0.0773 | 0.0091 | 0.0136 | 0.0045 |
| xx_only | 0.75 | 165/55 | 0.0818 | 0.0091 | 0.0152 | 0.0061 |
| xx_only | 0.9 | 198/22 | 0.1162 | 0.0227 | 0.0303 | 0.0126 |
| unrestricted_intensity_slot_sentence | 0.1 | 22/198 | 0.1338 | 0.0253 | 0.0253 | 0.0152 |
| unrestricted_intensity_slot_sentence | 0.25 | 55/165 | 0.0848 | 0.0121 | 0.0091 | 0.0061 |
| unrestricted_intensity_slot_sentence | 0.5 | 110/110 | 0.0818 | 0.0000 | 0.0091 | 0.0000 |
| unrestricted_intensity_slot_sentence | 0.75 | 165/55 | 0.0909 | 0.0121 | 0.0091 | 0.0061 |
| unrestricted_intensity_slot_sentence | 0.9 | 198/22 | 0.1136 | 0.0253 | 0.0278 | 0.0152 |
| xx_slot_sentence | 0.1 | 16/144 | 0.2639 | 0.0417 | 0.0278 | 0.0208 |
| xx_slot_sentence | 0.25 | 40/120 | 0.0750 | 0.0167 | 0.0167 | 0.0083 |
| xx_slot_sentence | 0.5 | 80/80 | 0.0625 | 0.0063 | 0.0125 | 0.0063 |
| xx_slot_sentence | 0.75 | 120/40 | 0.0792 | 0.0167 | 0.0292 | 0.0083 |
| xx_slot_sentence | 0.9 | 144/16 | 0.2639 | 0.0417 | 0.0278 | 0.0208 |

### 3.3 Fixed fully crossed selection/calibration/evaluation manifests (all eligible controlled blocks)
| Design | Role | Blocks | Rows | ESS | State counts 00/01/10/11 | Speaker fixed acc | Speaker opt NLL | Additive zero grad max | Source checks ok | Fixed nuisance flags |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---|
| historical_all6 | source_select | 60 | 960 | 960.0 | 240/240/240/240 | 0.500 | 0.693147 | 0.000 | True | sentence_pair |
| historical_all6 | source_assess | 65 | 1040 | 1040.0 | 260/260/260/260 | 0.500 | 0.693147 | 0.000 | True | sentence_pair |
| historical_all6 | development_assess | 87 | 1392 | 1392.0 | 348/348/348/348 | 0.500 | 0.693147 | 0.000 | True | sentence_pair |
| xx_only | source_select | 49 | 784 | 784.0 | 196/196/196/196 | 0.500 | 0.693147 | 0.000 | True | sentence_pair |
| xx_only | source_assess | 54 | 864 | 864.0 | 216/216/216/216 | 0.500 | 0.693147 | 0.000 | True | sentence_pair |
| xx_only | development_assess | 72 | 1152 | 1152.0 | 288/288/288/288 | 0.500 | 0.693147 | 0.000 | True | sentence_pair |
| unrestricted_intensity_slot_sentence | source_select | 50 | 800 | 800.0 | 200/200/200/200 | 0.500 | 0.693147 | 0.000 | True | none |
| unrestricted_intensity_slot_sentence | source_assess | 54 | 864 | 864.0 | 216/216/216/216 | 0.500 | 0.693147 | 0.000 | True | none |
| unrestricted_intensity_slot_sentence | development_assess | 72 | 1152 | 1152.0 | 288/288/288/288 | 0.500 | 0.693147 | 0.000 | True | none |
| xx_slot_sentence | source_select | 37 | 592 | 592.0 | 148/148/148/148 | 0.500 | 0.693147 | 0.000 | True | none |
| xx_slot_sentence | source_assess | 42 | 672 | 672.0 | 168/168/168/168 | 0.500 | 0.693147 | 0.000 | True | none |
| xx_slot_sentence | development_assess | 58 | 928 | 928.0 | 232/232/232/232 | 0.500 | 0.693147 | 0.000 | True | none |

## 4. Nuisance predictability and fit-to-other-role metadata lookup transfer (new manifests)
### 4.1 New-construction nuisance summary (chance-referenced)
| Design | Seeds/q with material training nuisance flags | Fixed-role material nuisance flags | Transfer flags (seed42 q=0.5→fixed) | All-fit→fixed transfer flags | Fixed-role cross flags |
|---|---|---|---:|---:|---:|
| historical_all6 | 31/35 | {'source_select': ['sentence_pair'], 'source_assess': ['sentence_pair'], 'development_assess': ['sentence_pair']} | 3 | 23 | 6 |
| xx_only | 33/35 | {'source_select': ['sentence_pair'], 'source_assess': ['sentence_pair'], 'development_assess': ['sentence_pair']} | 3 | 21 | 6 |
| unrestricted_intensity_slot_sentence | 0/35 | {'source_select': [], 'source_assess': [], 'development_assess': []} | 0 | 0 | 0 |
| xx_slot_sentence | 0/35 | {'source_select': [], 'source_assess': [], 'development_assess': []} | 0 | 0 | 0 |

### 4.2 Maximum fit-to-other-role transfer deviation by cue and design (all ordered fit→target pairs; balanced accuracy deviation from 0.5)
| Design | same_sentence | same_intensity | sentence_pair | intensity_pair | same_speaker | speaker_pair |
|---|---:|---:|---:|---:|---:|---:|
| historical_all6 | 0.016 (0.484) | 0.017 (0.517) | 0.173 (0.673) | 0.048 (0.548) | 0.000 (0.500) | 0.000 (0.500) |
| xx_only | 0.032 (0.532) | 0.000 (0.500) | 0.158 (0.658) | 0.000 (0.500) | 0.000 (0.500) | 0.000 (0.500) |
| unrestricted_intensity_slot_sentence | 0.000 (0.500) | 0.005 (0.505) | 0.000 (0.500) | 0.010 (0.510) | 0.000 (0.500) | 0.000 (0.500) |
| xx_slot_sentence | 0.000 (0.500) | 0.000 (0.500) | 0.000 (0.500) | 0.000 (0.500) | 0.000 (0.500) | 0.000 (0.500) |

Fixed-role cross-transfer material flags (counts and examples):
- historical_all6: 6 flags; examples: source_select_fixed->source_assess_fixed / sentence_pair (Δbal 0.120, ΔNLL 0.012); source_select_fixed->development_assess_fixed / sentence_pair (Δbal 0.098, ΔNLL 0.014); source_assess_fixed->source_select_fixed / sentence_pair (Δbal 0.146, ΔNLL -0.020); source_assess_fixed->development_assess_fixed / sentence_pair (Δbal 0.100, ΔNLL 0.015); development_assess_fixed->source_select_fixed / sentence_pair (Δbal 0.143, ΔNLL -0.045); development_assess_fixed->source_assess_fixed / sentence_pair (Δbal 0.113, ΔNLL -0.011)
- xx_only: 6 flags; examples: source_select_fixed->source_assess_fixed / sentence_pair (Δbal 0.124, ΔNLL -0.021); source_select_fixed->development_assess_fixed / sentence_pair (Δbal 0.115, ΔNLL -0.009); source_assess_fixed->source_select_fixed / sentence_pair (Δbal 0.115, ΔNLL -0.010); source_assess_fixed->development_assess_fixed / sentence_pair (Δbal 0.111, ΔNLL -0.010); development_assess_fixed->source_select_fixed / sentence_pair (Δbal 0.119, ΔNLL -0.016); development_assess_fixed->source_assess_fixed / sentence_pair (Δbal 0.137, ΔNLL -0.032)
- unrestricted_intensity_slot_sentence: 0 flags
- xx_slot_sentence: 0 flags

Transfer lookup definition: discrete Laplace-smoothed fit `(c1+0.5)/(c0+c1+1)` on fit support and apply to target support, unseen cue fallback 0.5; evaluated against chance balanced accuracy 0.5 and NLL ln2. Detailed ordered-pair transfer flags are stored in the receipt. Same-speaker/speaker-pair cues are speaker-derived and not nuisance; sentence/intensity cues are unintended nuisance.
