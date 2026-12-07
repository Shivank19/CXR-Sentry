# Additional analyses (Person 4)

Outputs in `results/person4/extra/`. Greedy report text was available only for the dev split, so the manual review uses dev.

## Uncertain statements counted as omissions (proposal, Section 4.6)
`uncertain_as_omission_20pct.csv`. The generator never writes an uncertain finding: no study has an uncertain generated statement about a reference-positive finding. E and E_with_uncertain are therefore identical on dev, risk_cal and test, and every number is unchanged (test: Q 0.510, D 0.510, NLL 0.490).

Exploratory variant, `ref_uncertain_variant_20pct.csv`: also count a reference-uncertain finding that the generator denies or omits as an error. Errors rise (test 98 to 118, dev 70 to 80, risk_cal 58 to 79). Q stays at or near the top on test (0.492, D 0.466, NLL 0.466, S 0.347, F 0.246, random 0.198). On dev, NLL and D are slightly ahead of Q (0.475 and 0.462 vs 0.450). The ranking of methods is not stable across splits.

## Clinical finding agreement (greedy vs reference, shared CheXbert labels)
`finding_agreement.csv`. A finding counts as positive when CheXbert says positive. On test, macro-averaged recall and F1 are 0.00 and macro-averaged kappa is -0.001. Agreement is high only because most findings are negative or unmentioned (accuracy 0.956 positive vs not positive, exact-state agreement 0.676). The generator produced 1 positive finding across the five findings in 550 test studies, against 119 in the references. It behaves almost as a normal-report template generator, which also explains the weak semantic entropy.

## Failure-case review (dev, top 20% by Q)
`failure_case_review_dev.csv`: 20 false alarms and 20 missed errors with reference text, generated text, CheXbert states and scores. The last two columns are for the manual verdict.
- False alarms: 16 of 20 have a normal reference and receive the identical normal template.
- Missed errors: 12 of 20 are cardiomegaly. In 7 of 20 the reference text has no clear positive wording, so these may be CheXbert labelling artefacts. The keyword check is automatic; verdicts need manual confirmation.
