# Assignment 5 — Cardiotocography

## Part 2 — Latent structure with EM

From the `Assignment5` folder, run:

```sh
python -m pip install -r requirements.txt
python part2.py
```

The script reads the [official UCI data CSV](https://archive.ics.uci.edu/static/public/193/data.csv).
For an offline run, download that CSV ahead of time and use `python part2.py --data data.csv`.
The data loader uses the 21 measurement columns and holds out both expert labels from the GMM inputs.
The stratified 70/15/15 split uses seed 42. Feature scaling is fitted on the training set.

The NumPy GMM uses diagonal covariances. That gives each component a separate variance for
every feature while fitting fewer parameters than a full covariance model. The trade-off is
that a single component cannot describe correlations between measurements. The initialization
uses uniform weights, means sampled from training rows, and the global training variances.
The E-step computes the posteriors in log space. The M-step updates the weights, means, and
variances, with a lower bound of 0.01 on each standardized variance. EM stops when the mean
training log likelihood increases by at most `1e-5`, or after 300 updates.

For each of 2, 4, and 6 components, the script tries eight fixed initialization seeds and
keeps the fit with the largest training log likelihood. It picks the component count with the
largest validation log likelihood. Validation labels are used only after fitting and selection
to interpret the components. The test split is reserved for the later supervised experiments.

Outputs are written to `results/part2/` by default. Pass `--output PATH` to change that location.

| File | Contents |
| --- | --- |
| `gmm_runs.csv` | Training and validation scores, iteration counts, and status for all restarts |
| `gmm_selection.png` | Validation scores by component count and training likelihood traces |
| `gmm_feature_profiles.png` | Standardized feature means and mixture weights by component |
| `gmm_label_memberships.png` | Mean soft GMM memberships and hard K-means assignments by validation label |
| `gmm_validation_memberships.csv` | Per-recording posteriors, entropy, and K-means assignments for validation |

Each row in the label heatmaps sums to 100% before rounding. The component and cluster numbers
are arbitrary within each algorithm. K-means gives a recording's entire contribution to its
nearest centroid. The GMM can distribute that contribution across several components and
provides a direct way to measure assignment ambiguity using posterior entropy.

### Results for the fixed split

The mean validation log likelihoods were -21.602, -17.327, and -16.193 for
2, 4, and 6 components, respectively. All eight six-component restarts scored higher
on validation than all eight four-component restarts. Six is therefore supported among
the counts tested. As it is also the largest count tested, these results leave open
whether additional components would improve the density fit.

Component 1 showed higher deceleration rates and lower heart-rate histogram mean
and median than the training averages. It received 59% of the validation pathologic
class's total membership mass. Component 6 received 57% of the suspect class's
membership mass, alongside 19% of the normal class's and 16% of the pathologic
class's mass. In all, 48 of 319 validation recordings had a largest membership
below 0.90. These overlaps motivate testing whether ambiguous recordings are
harder for the supervised classifier in Part 4.

## Part 3 - Neural network from scratch

From the `Assignment5` folder, run `python part3.py`. The command uses the same
data loader and stratified split as Part 2. Supply `--data data.csv` to use a local
copy of the official dataset. The test labels and features are held out for Part 4.

The network maps the 21 standardized features to 32 hidden units with a `tanh`
activation, then maps those hidden activations to three softmax probabilities.
The two weight matrices have shapes `21 x 32` and `32 x 3`. The biases start at
zero, and the weights use Xavier uniform initialization to control the scale
of the activations. The forward pass computes log-softmax after subtracting each
row's largest logit. Cross-entropy is the negative mean log probability of the
expert-assigned class.

Backpropagation starts with the softmax probabilities minus the one-hot targets,
divided by the batch size. The output weight gradient is the transpose of the
hidden activations multiplied by that output error. The hidden error multiplies
the output error by the transpose of the output weights, then applies the `tanh`
derivative elementwise. Multiplying the transpose of the input by the hidden
error gives the first-layer weight gradient. The bias gradients sum the
corresponding error across the batch.

Training uses shuffled mini-batches of 32 and a learning rate of 0.05. These
settings allow frequent updates with moderate steps on standardized inputs.
The run uses seed 0 and a maximum of 300 epochs. It stops after 40 epochs
without a strict improvement in validation macro-F1 and restores the best
checkpoint. Macro-F1 gives the three classes equal weight during selection.

The script verifies every weight and bias gradient of a small network against
central finite differences. It also trains a fresh network on 12 training
recordings, four per class, and checks that it correctly predicts all 12 and
reduces their cross-entropy below 0.05.

Outputs are written to `results/part3/` by default. Pass `--output PATH` to change
that location.

| File | Contents |
| --- | --- |
| `nn_training_curves.png` | Training and validation loss and validation macro-F1, with the selected epoch marked |
| `nn_training_history.csv` | Per-epoch losses and validation macro-F1 |
| `nn_tiny_overfit.png` | Training loss over updates on the 12-recording subset |
| `nn_summary.json` | Gradient-check errors, tiny-subset results, and selected checkpoint metrics |

## Part 4 - Project experiments

Run `python part4.py` from `Assignment5`. Use `--data data.csv` to run with a
local copy of the official CSV and `--output PATH` to change the output folder.

The four classifiers share the Part 2 and Part 3 data split. The baseline is
multinomial logistic regression on the 21 standardized measurements with
L2 regularization (`C=1`). The three NumPy networks share the Part 3 architecture
and training settings. They differ in their inputs: original features, GMM
membership probabilities, or both. The GMM is selected by the Part 2 procedure,
without labels. The network inputs derived from the GMM are standardized using
only the training responsibilities. The entropy calculation uses the original
probabilities.

Each network uses ten paired training seeds (0 through 9), and every run
restores its best validation macro-F1 checkpoint before test evaluation.
The results report the mean and sample standard deviation across seeds.
The seed standard deviations describe training variability on this fixed split.
Logistic regression is deterministic and is evaluated once.

The low-, medium-, and high-ambiguity groups use the 1/3 and 2/3 quantiles of
validation membership entropy. The test set uses the same thresholds. The
subgroup analysis reports sample sizes and error rates for all recordings and
within each expert label, so differences in class composition are visible.
The row-normalized confusion matrices show which labels are confused. Suspect
precision is reported alongside recall to track the effect of additional suspect
predictions.

| File in `results/part4/` | Contents |
| --- | --- |
| `model_summary.csv` | Mean test macro-F1, per-class recall, suspect precision, and seed standard deviations |
| `model_metrics_by_seed.csv` | Selected epoch, validation score, and test metrics for each run |
| `paired_gmm_effect.csv` | Combined-minus-original network metric differences for matched seeds |
| `ambiguity_errors.csv` | Test subgroup sizes and error rates with seed standard deviations |
| `part4_error_by_ambiguity.png` | Overall and within-class test errors by ambiguity group, with seed standard deviations clipped to the 0–100% range |
| `confusion_matrices.csv` | Mean test confusion counts and within-class proportions |
| `part4_confusion_matrices.png` | Row-normalized confusion matrices for the four classifiers |
| `experiment_setup.json` | Selected GMM, validation entropy thresholds, test counts, and network seeds |

### Results for the fixed split

| Model | Test macro-F1 | Suspect recall |
| --- | ---: | ---: |
| Logistic regression | 0.7784 | 0.7500 |
| NN on original features | 0.7794 ± 0.0257 | 0.6886 ± 0.0587 |
| NN on GMM memberships | 0.4591 ± 0.0488 | 0.0591 ± 0.1869 |
| NN on original features and GMM memberships | 0.7742 ± 0.0218 | 0.6614 ± 0.0629 |

For the original-feature network, mean test error fell from 15.9% in the low-ambiguity
group to 6.3% in the high-ambiguity group. Within the suspect class, the error rate
rose from 20.0% to 73.3%, although the high-ambiguity estimate uses only three suspect
recordings. The high-ambiguity group contained 101 normal recordings out of 107 total,
so the overall rates reflect the subgroup's class composition as well as within-class
errors. These data give mixed evidence that ambiguity marks harder recordings.

Adding the GMM membership features reduced mean suspect recall by 2.7 percentage
points and changed mean suspect precision from 63.9% to 64.7%. The membership-only
network performed substantially worse overall and classified an average of 94.1%
of suspect recordings as normal. One possible explanation is that the six mixture
memberships compress feature differences that matter for predicting the expert label.
