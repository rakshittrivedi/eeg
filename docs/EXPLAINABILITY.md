# Model Explainability & Neurophysiological Attribution

**Module:** `src/explainability.py`  
**Outputs:** `outputs/plots/explainability/`

---

## 1. Overview

Clinical EEG and RL decision-support pipelines require transparent attribution to verify that models rely on neurophysiologically plausible spectral signatures rather than confounding noise or metadata artifacts. This repository implements three complementary explainability layers:

1. **SHAP (SHapley Additive exPlanations):** Game-theoretic local and global feature attributions via `shap.KernelExplainer`, supporting both scikit-learn pipelines and RL agents (`DQNAgent`, `PPOAgent`, `A2CAgent`, `A3CAgent`) through a unified `predict_proba` wrapper.
2. **Permutation Feature Importance:** Model-agnostic accuracy sensitivity measured over repeated seeded feature permutations.
3. **EEG Channel Importance Analysis:** Spatial electrode attribution for multichannel epoch-based deep learning models (`EEGNet`, `DeepConvNet`, `ShallowConvNet`) via both:
   - **Gradient Saliency:** $\mathbb{E}_{b, t} \left[\left|\frac{\partial \text{logit}_{\text{PD}}}{\partial X_{b, c, t}}\right|\right]$
   - **Channel Occlusion Sensitivity:** Mean prediction probability shift and accuracy drop when zeroing channel $c$.

---

## 2. Usage

### Tabular SHAP & Permutation Importance (Classical ML or RL Agents)

```python
from explainability import compute_shap_importance, compute_permutation_importance

shap_df, shap_values = compute_shap_importance(
    model, X_train, X_test, feature_names, nsamples=100, seed=42
)
perm_df = compute_permutation_importance(
    model, X_test, y_test, feature_names, n_repeats=10, seed=42
)
```

### Channel Importance for End-to-End EEG Networks

```python
from explainability import compute_channel_importance

ch_saliency = compute_channel_importance(
    eegnet_model, X_epochs_test, y_test, channel_names=ch_names, method="saliency"
)
ch_occlusion = compute_channel_importance(
    eegnet_model, X_epochs_test, y_test, channel_names=ch_names, method="occlusion"
)
```

### Generating Visualizations

```bash
python src/explainability.py
```

Outputs generated in `outputs/plots/explainability/`:
- `shap_feature_importance.png` and `shap_importance.csv`
- `permutation_feature_importance.png` and `permutation_importance.csv`
- `channel_importance.png` and `channel_importance.csv`

---

## 3. Methodological Caveats

- **Correlated Spectral Features:** Band powers (`delta`, `theta`, `alpha`, `beta`) and derived ratios (`delta_theta_ratio`, `alpha_theta_ratio`, `beta_alpha_ratio`) exhibit collinearity; `KernelExplainer` treats features independently under background sampling, so attributions should be interpreted alongside permutation importance.
- **Synthetic Cohort Demonstration:** Generated plots in `outputs/plots/explainability/` reflect the deterministic synthetic EEG cohort (`benchmark/synthetic_eeg.py`) used for pipeline validation when clinical `.bdf` data is unavailable.
