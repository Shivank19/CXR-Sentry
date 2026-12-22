# Additional analyses (Section 4)

Outputs in `results/section4/extra/`. Greedy report text was available only for the dev split, so the manual review uses dev.

## Uncertain statements counted as omissions (proposal, Section 4.6)
`uncertain_as_omission_20pct.csv`. The generator never writes an uncertain finding: no study has an uncertain generated statement about a reference-positive finding. E and E_with_uncertain are therefore identical on dev, risk_cal and test, and every number is unchanged (test: Q 0.510, D 0.510, NLL 0.490).

Exploratory variant, `ref_uncertain_variant_20pct.csv`: also count a reference-uncertain finding that the generator denies or omits as an error. Errors rise (test 98 to 118, dev 70 to 80, risk_cal 58 to 79). Q stays at or near the top on test (0.492, D 0.466, NLL 0.466, S 0.347, F 0.246, random 0.198). On dev, NLL and D are slightly ahead of Q (0.475 and 0.462 vs 0.450). The ranking of methods is not stable across splits.

## Clinical finding agreement (greedy vs reference, shared CheXbert labels)
`finding_agreement.csv`. A finding counts as positive when CheXbert says positive. On test, macro-averaged recall and F1 are 0.00 and macro-averaged kappa is -0.001. Agreement is high only because most findings are negative or unmentioned (accuracy 0.956 positive vs not positive, exact-state agreement 0.676). The generator produced 1 positive finding across the five findings in 550 test studies, against 119 in the references. It behaves almost as a normal-report template generator, which also explains the weak semantic entropy.

## Failure-case review (dev, top 20% by Q)
`failure_case_review_dev.csv`: 20 false alarms and 20 missed errors with reference text, generated text, CheXbert states, scores and verdicts (read by hand).
- False alarms: 13 pair a normal reference with a normal generated report. The other 7 have an abnormality in the reference outside the five scored findings (nodule, bronchitis, cystic fibrosis, calcified nodes, dextrocardia, aortic calcification, emphysema) that the generated report calls normal. The flag was reasonable but the error proxy cannot count it.
- Missed errors: 12 are real (the reference clearly states the finding: 6 cardiomegaly, 4 atelectasis, 1 consolidation, 1 pleural effusion), 4 are likely CheXbert labelling artefacts (reference says heart normal, label says cardiomegaly), and 4 are ambiguous (heart size at the upper limit of normal, or atelectasis versus scar).
