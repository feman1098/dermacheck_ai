# DermaCheck AI — integration and deployment checklist

- [x] Preserve existing Streamlit UI and pages.
- [x] Add new seven-class model at `models/final/dermacheck_final.keras`.
- [x] Add evaluated domain model at `models/domain_validator.keras`.
- [x] Add class mapping JSON files.
- [x] Run the domain gate before seven-class inference.
- [x] Ensure ordinary technical checks do not replace the learned domain gate.
- [x] Store domain-validator test metrics and limitations.
- [x] Do not reuse the old model's uncertainty threshold.
- [ ] Install dependencies in a TensorFlow-enabled environment and load both models.
- [ ] Run Streamlit locally and test valid dermatoscopic images, PAD-style clinical photos, and real-world unrelated images.
- [ ] Review any false accept/reject cases.
- [ ] Push the updated project to GitHub and wait for Streamlit Cloud deployment.
- [ ] Test the deployed URL from a fresh browser session.

## Reported metrics

- Seven-class classifier: test accuracy 0.6308; macro-F1 0.4881 (reported from the Colab session).
- Domain validator: test accuracy 0.9733 on 600 selected samples; see `evaluation/results/domain_validator_test_evaluation.json`.

## Known limitation

CIFAR-10 non-skin test examples were 32×32 source images. High domain-validator accuracy on this dataset is not proof of broad real-world OOD rejection. This remains an educational prototype, not a diagnostic system.
