# SkyMiners | FEE308 final study

[Watch the presentation on YouTube](https://youtu.be/eLuGqoYBC5w?si=4Yz7iz11nCFb2Kld) · [Project report](EgemenSahin_23040102036_SkyMiners_FEE308_ProjectReport.pdf) · [PowerPoint slides](EgemenSahin_23040102036_SkyMiners_FEE308_Presentation.pptx) · [MP4 recording](EgemenSahin_23040102036_SkyMiners_FEE308_Presentation.mp4)

Can post-flight ratings distinguish satisfied passengers from neutral or dissatisfied passengers? The full random forest won on mean validation macro F1 (0.95978). It scored 0.95857 on the final holdout. See results/comparison.csv for unrounded scores, times in seconds and all confusion counts.

## Windows / VS Code

Open this directory as the workspace. Select Python 3.12. In the VS Code terminal run:

    py -3.12 -m venv .venv
    .venv\\Scripts\\python.exe -m pip install -r requirements-final.txt
    .venv\\Scripts\\python.exe run_final.py

Use the VS Code Python and Jupyter extensions. Select .venv as the notebook kernel. Run the numbered notebooks from the top. With supplied outputs you can inspect the notebooks immediately after installation. Their default mode reproduces training EDA and reads the recorded evaluations without reusing the test labels. The portable numbered .py files separately reproduce the full reference and the named member's path if needed. They write individual result files. They are alternative entry points, not additional tuning steps. The single team command above rebuilds the authoritative team comparison for both notebooks. A full run can take several minutes. Use a fresh environment instead of mixing in the original requirements.txt.

## Data and provenance

T. Klein, Airline Passenger Satisfaction, Kaggle, https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction
Team snapshot: https://github.com/MrClexx1/Airline-Passenger-Satisfaction- commit 41834d3.
Keep train.csv and test.csv under data/raw. The private working copy omits id and the export index. The code also accepts the two original source files at these locations and excludes both columns. No raw identifiers are needed. No data licence is granted by this repository. Kaggle labels this release Other. Verify rights before redistribution. If data are missing, obtain the two files from Kaggle under the applicable terms.
 
## Protocol

The team merged the supplied files in train-then-test order and made one new stratified holdout using seed 308, following the assessment sheet. No original split benchmarks are claimed. All models use identical 5-fold shuffled stratification on the training partition. The full reference has 24 encoded columns. Egemen uses 16 ANOVA columns and Tarık uses 14 tree-ranked columns. Counts refer to transformed inputs, with 22 raw predictors. All weight, imputation, scaling and selection decisions are local to training folds. Five models run for each path. CV macro F1 selects settings and the winner. Standard deviations use ddof=0. The common test table is produced only after selection. The original benchmark ran the paths concurrently, with two search workers per path. Reproduction runs paths sequentially to save memory. Timing varies.

## Files

- common.py defines the split, grid search and pipelines.
- explore.py produces training-only summaries and plots.
- evaluate.py locks the CV winner and scores the holdout. review.py formats comparisons.
- results/ stores the two model-selection paths, full reference, subgroup audit and training plots.
- The two FEE308 notebooks include executed outputs. The last cell highlights column maxima.
- See the final report for references and AI assistance disclosure. No trained pickles are needed.
