# Bias-in-SHAP-Values

SHAP is widely used to support knowledge-based reasoning about black-box models, but in imbalanced learning settings, explanation results can be misleading. Besides, model families may differ in predictive multiplicity, i.e., several models can reach similar accuracy with different decision functions, so SHAP rankings may change after retraining.
We investigate these coupled effects using five binary datasets and four model families (Random Forest, XGBoost, MLP, polynomial logistic regression) across repeated resamples at artificially induced imbalance ratios, analysing SHAP distributions and feature-rank stability.

To show whether SHAP changes come with changes in the fitted model, we introduce model-specific stability indicators: a Predictive Complexity Score (PCS), the mean depth of the tree paths followed by minority-class instances, for tree ensembles, and the Variance of Model Parameters (VMP) across resamples for MLP and polynomial models.
Our results show that severe imbalance increases SHAP dispersion across resamples significantly in 16 of 20 dataset and model combinations and makes top-ranked feature sets less stable, consistent with increased predictive multiplicity. A factorial ablation shows that retraining the model accounts for most of this dispersion, and KernelSHAP gives the same trends. SHAP dispersion varies with both indicators (mean $\rho=-0.68$ for PCS, $0.41$ for VMP).

We conclude with a practical protocol for extracting more stable, actionable knowledge from SHAP under imbalance: practitioners should report ranking stability and a model-stability indicator before interpreting SHAP rankings, and declare features whose importance depends on the training resample as not identifiable.
