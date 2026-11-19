# Experiment 2: drift-metric comparison

This protocol is recorded before new metric scoring. It is a retrospective analysis
of previously published trajectories, not a preregistered study or a new untouched
test holdout. The supervisor's brief (Nafas_Mohebi_work-1.pdf, pp. 3-6) requests
metric/loss correlation, false alarms, misses, ROC and delay versus threshold.

## Fixed scope

Replay all five saved conditions, seeds 42/43/44 and rounds 0-20. No training,
noise, erasure or realignment. Primary: transmit the selected Tx prototype.
Secondary: transmit the image embedding directly (receiver cosine normalization
makes raw and unit messages equivalent on this error-free channel). Never pool the
two payloads when selecting a threshold. The historical heads, books, partitions
and initial checkpoint are unchanged. Historical input hashes are verified.

All 3,500 remaining validation images calibrate thresholds; all 10,000 test images
score each test point. The separate 1,000 probes measure cross-endpoint diagnostics;
the 500 anchors remain unused. The original baseline head was selected using all
5,000 validation images, so these are not previously unseen validation/probe sets.
No test image fits a head, prototype, metric weight or threshold.

## Metrics, oriented so that larger values mean suspected trouble

Cross-endpoint diagnostics (not free receiver-only signals):

1. Mean matched-prototype cosine distance.
2. Mean matched-prototype Euclidean distance (unit prototypes).
3. Uncentered orthogonal Procrustes residual on raw probe embeddings, divided by
   sqrt(1000): min_Q ||Z_T Q - Z_R||_F / sqrt(n), Q^T Q = I. This fits an
   orthogonal diagnostic map only; it does not apply alignment to task messages.
4. 1 - centered linear CKA on raw probe embeddings.
5. KL(P_T || P_R) of local predicted-class histograms on the same probes, adding
   one count to each class before normalization (natural logarithms).
6. Local prediction disagreement on the same probes. Each endpoint classifies its
   own embedding against its own book. This is not Tx-versus-message-decoder error.

Receiver-observable signals, computed over the received task-message batch:

7. Mean 1 - max softmax(cosine scores / 1.0). These probabilities are an uncalibrated
   score transformation, not an estimated probability of correctness.
8. Mean 1 - (largest cosine score - second largest cosine score).
9. Mean 1 - largest cosine score.
10. KL of current Rx predicted-class usage versus aligned validation Rx usage;
    both histograms use +1 pseudocount per class. The reference is frozen from
    validation round 0 for both validation and test; true labels are not used.

No metric sign, normalization, temperature or smoothing is tuned using test data.
Diagnostics use the same independent probe set in both evaluations; the accuracy
labels and receiver-observable messages differ by split.

## Outcomes and detector

Task error = 1 - receiver accuracy. Signed degradation in percentage points =
100 * (aligned split accuracy - current accuracy). Positive event label means a
loss of at least 5 percentage points, a declared operational choice, not a value
specified by the supervisor. Also retain Tx accuracy, extra mismatch errors and
cross-entropy of the temperature-1 receiver scores. Ground-truth labels serve only
evaluation and validation threshold calibration, never the online signal.

Use a memoryless alarm S_t > threshold, corresponding to the brief's threshold
form (equation 12). No CUSUM, alarm reset, corrective update or budget optimization
is simulated. Exclude round 0 from correlation, threshold fitting and ROC counts:
300 condition-seed-round observations per split and payload, not 300 independent
experiments. Repeated no-update seeds are retained for the declared equal weighting.

For each metric: validation candidate thresholds are its distinct observed values
plus -1e30 (always alarm) and +1e30 (never alarm). Among thresholds with validation
false-alarm rate <= 5%, maximize true-positive rate, then minimize false-alarm rate,
then choose the largest threshold. Freeze all thresholds, candidate grids and
validation-only rankings in validation_selection.json before computing test scores.

Report two validation rankings within each access group: strongest signed Spearman
correlation with task error, and best detector (highest TPR, then lowest FPR, then
highest Spearman). Exact ties use the metric order above. No test-based reselection.

Pearson and average-tie-rank Spearman correlations use all rounds 1-20, as well as
per-condition breakdowns (undefined values are null). Curves use the frozen
validation threshold grid. Also report exact empirical rank AUROC, without choosing
a new threshold on test. P_FA = FP/(FP+TN), P_MD = FN/(FN+TP).

Delay: onset is the first round whose accuracy drop is >= 5 pp. Detection is the
first alarm at a positive round on/after onset; delay is detection minus onset.
An episode never detected is right-censored (null delay), not assigned zero.
Report detected/eligible trajectories, conditional mean delay, and alarms before
onset alongside delay curves. This is a retrospective first-degradation episode
summary; no future-loss forecasting claim is made. Report per-seed results and
sample SD where defined; no independent-observation confidence intervals.

## Limits and communication accounting

Probe metrics require paired Tx/Rx information. Float32 prototype exchange costs
10*128*32 = 40,960 raw bits; 1,000 Tx probe embeddings cost 4,096,000 raw bits,
excluding headers/input access. Class predictions can use 4,000 raw fixed-width
bits; ten histogram counts up to 1,000 use 100 raw bits. These are illustrative
measurement payloads, not measured network traffic. Receiver proxies add no
communication when task messages are already available. No alignment is performed.

With prototype messages the receiver can be confident about a wrongly selected
Tx class: a good mismatch proxy may fail to detect Tx semantic errors. Conversely,
a geometric metric can rise while task decisions remain unchanged. Both are
possible negative findings. Same images, one initialization, three local seeds,
custom PIL blur (not CIFAR-10-C), one drift family and only 20 rounds limit inference.
Noise robustness and event-triggered correction are separate follow-up experiments.
