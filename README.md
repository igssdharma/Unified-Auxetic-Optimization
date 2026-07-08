# Unified-Auxetic-Optimization

Python code and data for the manuscript *"A Unified Morphology-Space Framework for Surrogate-Based Multi-Objective Optimization of Auxetic Structures"* (Structural and Multidisciplinary Optimization).

The framework encodes the double-arrowhead (DAH) and re-entrant honeycomb (RH) auxetic morphologies, together with the hybrid configurations between them, in a single continuous five-dimensional design space. A Gaussian process regression surrogate trained on high-fidelity crash and thermal simulations drives an NSGA-II search, and the objective space is interpreted with SHAP and anchored ICE.

## Files
- `unified_ml_analysis.py` — GPR surrogate (LOO-CV), SHAP and PDP/ICE, NSGA-II (DAH / RH / unified). Produces Figures 6-11 and 14.
- `auxetic_pipeline.py` — parameterization, morphological-family classification, Latin-hypercube sampling, data aggregation.
- `ML_Data_Agg_3.0.2.xlsx` — dataset: Latin-hypercube samples (L12, h34, h5, h6, t, family) with crash (SEA) and thermal (Epsilon) responses. Sheet `SEA`; 100 samples, 74 after the documented filtering (t >= 0.8 and outlier removal).
- `figures/` — scripts that regenerate the parameterization and design-map figures.

## Requirements
```
pip install -r requirements.txt
```

## Reproducibility
Place `ML_Data_Agg_3.0.2.xlsx` in the repository root and run:
```
python unified_ml_analysis.py
```
This trains the two GPR surrogates under leave-one-out cross-validation, computes SHAP importances and anchored ICE interactions, and runs the three NSGA-II searches (DAH-only, RH-only, unified). The parameterization figures (1-3) are parametric and need no dataset; regenerate them directly, e.g. `python figures/generate_param_effects.py`.

## Citation
Please cite the published article once available.
