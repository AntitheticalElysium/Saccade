# Keep the task and measurements, change when the network must answer

An observation made after the [channel test](CHANNEL.md) began. Both first full-credit pooled Mambas taught only relative displacement recovered useful correction and placement. The later questions about two hidden sites got worse (3.11 and 3.52 cm additional error on distinct pairs under severe drift). This follow-up is specifically about **why that can happen in a competent neural learner**. It has no extra permanent prediction, score for named objects, planning label, extra memory or additional optimizer step.

### Distinguish arriving, retaining and revising

For each pair of dates s and t with s ≤ t−5, the original movement lesson asks what the earlier displacement should be, given evidence through t−1 and the incoming motion. That is filtering. At u > t both of those dates are old. We can ask the **same** question of the later state. It has received more observations and no label at inference. In estimation theory inferring an earlier state after later evidence is smoothing. A full backwards pass at training time is different. It lets a loss at t train earlier writes. It never requires the state at u to answer a question about s and t.

### Matched transfer of the same lesson

On each training step keep **the exact same** 32 samples of s at every t, the same vectors, headings, uncertainty intervals and weights as the original. For the first 16 questions in each row score the output as before. For the remaining 16, ask for that same pair from a later state at u sampled uniformly among t+1 through 959. At the last step keep the original read. Preserve the axes of the existing physical lesson and the complete displacement teacher. In either case use the *difference between the same two times* as the query. Only the state used to answer is different.

Use the same two ordinary Mambas with pooled inputs, and the matching explicit controls, with the full derivative. Stopping step 720, both 1381 and 2227, six complete passes. Use the originals from the first comparison. No extra frame, mixer or supervision. Verify identity of the no-delay value, derivative and first zero-output value. Verify all questions are legal and that late outputs receive different gradient. For reproducibility draw the late dates on a private generator with seed 198813 + update index. The number of labels per forecast origin stays the same. Later states do have a larger share of the total gradient. This is intentional.

Primary test on the 96 DEV mazes is **after both went out of sight versus holding at disappearance**, severe drift, the last question in each distinct pair and gap. Both object-center and actual ray separation must improve with paired walk uncertainty. Also compare the *absolute later error*, so degrading the earlier answer cannot earn a success. Compare keeping the actual later observations with withholding the selected informative surface comparisons on the original 723 gaps. For a positive claim about later revision through the measurements require a benefit over holding and over withholding on the two metrics, also repeating on the other 711 gaps. Matched controls, no later consultation of target imagery, mild and clean results stay visible. Report retention as a separate outcome if the test for useful revision does not pass. Check the same 256-step drift and clean-placement criteria as in the original neural study. These are previously studied worlds. Additional evidence from novel trials would be needed before adoption.

No change to the developmental experiment. Consider a change to the world objective only if there is a reliable and useful improvement. A negative here means this specific timing change was insufficient. It cannot establish that a network is unable to do estimation or smoothing.

[Filtering, smoothing and prediction in robotics](https://www.cs.cmu.edu/~kaess/pub/Dellaert17fnt.pdf) are related problems. The delayed question is a training intervention to elicit smoothing in a forward state. The agent never runs a graph solver.

## Result

[Full comparison](timing_comparison.json) · [Learner](later30.py) · [Score](late_score30.py) · [GPU check](later_check.json). Without moving the read time the scalar objective agreed exactly, and the two sets of derivatives agreed to within 0.000012% in relative norm. Moving half the questions left the first zero correction's value unchanged and altered the gradient arriving at the time-varying estimate.

Both starts of the ordinary network still passed the current-to-old test. Averaged over starts, the 256-step errors went from 35.48 to 35.14 cm under mild drift and from 116.94 to 115.70 cm under severe drift. Clean placement was 98.88%. Under severe drift the distinct-pair error at the last question was 0.81 [0.41,1.21] cm better than under the original lesson. **That gain was already there when both objects disappeared.** It was 0.88 [0.22,1.58] cm then. Subsequently, the error still grew by 3.39 [1.80,5.00] cm at the centers and 4.33 [2.63,6.05] cm at the original ray endpoints. The change to the center deterioration was +0.08 [−0.65,+0.84] cm. Mild deterioration was 1.24 [0.50,1.97] cm. More accurate average prediction of the past did not mean revising it after disappearance.

With the structured reference, the severe errors changed by −0.57 [−2.10,+1.06] cm at the centers and −0.04 [−1.82,+1.89] cm at the endpoints. The milder ray result improved by 1.46 [0.72,2.17] cm while the centers were unresolved (−0.32 [−0.93,+0.29] cm). The present-to-old errors of 31.56 and 107.62 cm were both a little worse than the original. There is insufficient support here for changing the AP objective to use the retimed lesson.

## A new observation can be useful even when the whole estimate deteriorates

[DEV severe](scan_revised_dev_poor.json) · [Other 96 walks severe](scan_revised_probe_poor.json) · [DEV mild](scan_revised_dev_good.json) · [Causal interventions](scan_cues30.py). All 48 readings (two starts for eight conditions on three panels) respected the prefix of the intervention exactly. Only the signal at selected later measurements is removed. Repeated questions about one walk are resampled together. The effect of keeping that evidence in the neural learner with later lessons is reported as **reduction** in separation error, in millimeters.

| Evidence | First severe, 723 | Second severe, 711 |
|---|---:|---:|
| Centers, keeping vs removing the linked comparison | 5.4 [2.0,9.2] | 3.7 [1.4,6.3] |
| Rays, keeping vs removing the linked comparison | 7.0 [3.6,10.8] | 3.1 [0.5,5.9] |
| Centers, removing other vs removing linked comparisons | 3.4 [0.5,6.6] | 1.4 [−0.4,3.2] |
| Centers, final estimate vs holding at disappearance | −27.6 [−50.7,−5.7] | −29.7 [−54.8,−5.0] |

The first row's gain occurs in both training starts. It is small relative to the effect of removing the information on the estimated vector itself (30.3 and 25.0 mm). The difference against removing other measurements is less clear in the second panel. In the strict subsets where *no* proposal in the intervening period opened a target view (54 and 46 gaps), the improvements were +3.2 [−9.2,16.9] and −2.5 [−12.8,7.7] mm. No unique inference about truly isolated places is warranted there. The original pooled fit benefited by 3.8 and 1.6 mm, the latter interval including zero. The shared-axis fit by 3.3 and 1.9 mm, with both intervals including zero. This is evidence of some constructive use of new information. It does not prove a superior training method, a specific need for these comparisons over other ones, or the complete revision claim.
