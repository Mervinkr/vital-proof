# Healthcare simulation results

## VitalProof alarm-aware follow-up

The follow-up reuses the 562/188 split to compare alarm-aware two-lead models. Each policy's review threshold targeted 95% true alarms left unflagged on development out-of-fold predictions. The holdout is the same public holdout used for the initial model. This comparison is exploratory, and patient independence is unverified.

| Policy | True alarms unflagged | False alarms flagged | Extra channel-s | Challenge-cost score |
|---|---:|---:|---:|---:|
| Keep all | 74/74 | 0/114 | 0.00 | 39.4 |
| ECG only | 69/74 | 70/114 | 0.00 | 66.8 |
| Fixed | 68/74 | 70/114 | 12.00 | 65.1 |
| Adaptive | 68/74 | 77/114 | 7.47 | 68.4 |
| Always-on | 64/74 | 72/114 | 16.15 | 59.6 |

Against fixed acquisition, adaptive flagged seven more false alarms at the same true-alarm count and used 37.8% fewer auxiliary channel-seconds. Against ECG only, adaptive flagged seven more false alarms and one more true alarm. Adaptive did not reach its 95% development target on the public holdout. All review flags were advisory, and all original alarms remained visible. “Unflagged” includes insufficient evidence and differs from explicit confirmation in the initial model's table below.

The archived winning entry from Plešinger and colleagues scored 79.5 versus 69.0 for adaptive on the 104 five-minute holdout records under the Challenge formula. The comparison reads the entry's published answers for those public records. It does not rerun its MATLAB code or reproduce the official hidden-test evaluation. [PhysioNet software index](https://archive.physionet.org/challenge/2015/sources/)

## VitalProof alarm evaluation

All 750 records from the public PhysioNet Challenge 2015 training release passed SHA-256 verification against the publisher manifest, covering 1,501 files including the record list. The fixed seed split used 562 records for fit and 188 for evaluation. The holdout included 74 true and 114 false alarms. Patient-level split independence could not be verified with the public IDs.

| Policy | True alarms retained | False alarms flagged for review | Abstention | Extra channel-s | p95 policy compute |
|---|---:|---:|---:|---:|---:|
| ECG only | 51.4% | 37.7% | 43.6% | 0.00 | 0.26 ms |
| Fixed | 33.8% | 42.1% | 48.9% | 12.00 | 0.51 ms |
| Adaptive | 31.1% | 43.0% | 46.3% | 11.36 | 4.34 ms |
| Always-on | 33.8% | 38.6% | 52.7% | 16.15 | 0.72 ms |

Adaptive acquisition exposed 5.3% fewer auxiliary channel-seconds than fixed acquisition and retained two fewer of the 74 true alarms at the frozen thresholds. The original alarm remained displayed in every case. Policy compute excludes waveform extraction, communication, and physical acquisition time. Channel-seconds describe the replay and do not establish a device power saving.

The submission demo uses the fixed policy. On its selected held-out example, `b757l`, the policy acquires arterial pressure because PPG is absent and the model score for a true alarm changes from 0.185 to 0.681. The video shows that case alongside the complete held-out comparison.

## VitalProof sensor checks

The BIDMC smoke replay read 1,500 ECG and 1,500 PPG samples at 125 Hz from a 12-second synchronized window. Both detector rates were 90 bpm on that example. The replay test confirmed that PPG is inaccessible before a request and that later samples remain hidden.

On one annotated BUT QDB recording, the sampled class-3 ECG window had substantially higher synchronized motion than the sampled class-1 window. The simple ECG quality rule accepted all three sampled windows. NeuroKit2's Zhao method rejected the class-3 example and rated both other windows excellent. This comparison covers three windows from one recording. The separate Pulse Transit Time PPG check read actual optical pulse, attachment pressure, and accelerometer values. Its 12-second walk window contained 18 annotated ECG beats. The ECG and PPG estimators returned 95 and 90 bpm, respectively.

Missing, delayed, flatline, and conflicting signals were exercised on a held-out record. All four scenarios preserved the source alarm. Unit tests cover channel permissions, the sample cutoff, the acquisition cap, alert preservation, and the conservative threshold's boundary.

## NeuroStep pilot

Eight participants contributed one session each. Pose extraction completed in 395 seconds of wall time with concurrent workers on the NVIDIA RTX 5070 Ti laptop GPU. Upstream tracking produced valid pose frames for 28,759 of 28,789 frames. The two outer folds yielded 933 evaluated pose windows. Both arms used fixed six-epoch limits and a 0.5 cue threshold. The recorded checkpoint selection used separate inner-validation participants in each outer fold.

| Model | Held-out fold | Balanced accuracy | Cue active | Event recall | False cue starts/min |
|---|---:|---:|---:|---:|---:|
| Camera only | 0 | 50.0% | 100.0% | 20.0% | 0.40 |
| Camera only | 1 | 50.0% | 100.0% | 8.3% | 0.41 |
| Distilled | 0 | 50.0% | 100.0% | 20.0% | 0.40 |
| Distilled | 1 | 41.2% | 64.1% | 16.7% | 1.76 |

Event recall counts annotated freezes containing a new cue activation. The cue-active percentage exposes a failure that the event metric alone would obscure. Distillation did not improve balanced accuracy, and the camera-only baseline activated the cue continuously after warmup. The rendered held-out replay for session `PDFE02_1` includes cue transitions generated by the distilled model. These results characterize a small engineering pilot with reduced pose and ST-GCN configurations.

Machine-readable results and generated videos are retained locally under `outputs`. Source recordings, intermediate caches, and model weights are excluded from Git.
