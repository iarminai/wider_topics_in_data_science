# Dynamic Functional Brain Graphs for Motor-Imagery State Decoding from EEG

<p align="center">
  <img alt="Project: Dynamic Functional Brain Graphs" src="https://img.shields.io/badge/Project-Dynamic%20Functional%20Brain%20Graphs-0F172A?style=flat-square&labelColor=020617" />
  <img alt="Module: Advanced Wider Topics in Data Science" src="https://img.shields.io/badge/Module-Advanced%20Wider%20Topics%20in%20Data%20Science-1E3A8A?style=flat-square&labelColor=020617" />
  <img alt="Research Area: EEG Motor-Imagery Decoding" src="https://img.shields.io/badge/Research%20Area-EEG%20Motor--Imagery%20Decoding-1E40AF?style=flat-square&labelColor=020617" />
  <img alt="Domain: Neurophysiological Graph Learning" src="https://img.shields.io/badge/Domain-Neurophysiological%20Graph%20Learning-B91C1C?style=flat-square&labelColor=020617" />
  <img alt="Data: PhysioNet EEG Motor Movement/Imagery" src="https://img.shields.io/badge/Data-PhysioNet%20EEG%20Motor%20Movement%2FImagery-1D4ED8?style=flat-square&labelColor=020617" />
  <img alt="Methods: Phase-Locking Value, Dynamic Graphs, Subject-Aware CV" src="https://img.shields.io/badge/Methods-Phase--Locking%20Value%20%7C%20Dynamic%20Graphs%20%7C%20Subject--Aware%20CV-172554?style=flat-square&labelColor=020617" />
  <img alt="Focus: Leakage-Aware Brain-State Decoding" src="https://img.shields.io/badge/Focus-Leakage--Aware%20Brain--State%20Decoding-991B1B?style=flat-square&labelColor=020617" />
</p>

**Module:** Wider Topics in Data Science  
**Academic Context:** Artificial Intelligence and Data Science  
**Empirical Context:** Dynamic graph representation learning for real EEG motor-imagery decoding  
**Artefact Type:** Reproducible research report with executable notebook implementation  

---

<p align="center">
  <img src="figures/01_project_graphical_abstract.png" alt="Graphical abstract showing representative left- and right-hand motor-imagery EEG trials and the end-to-end dynamic graph decoding pipeline" width="100%">
</p>

## Abstract

This report presents a reproducible, leakage-aware framework for decoding left- versus right-fist motor imagery from electroencephalography (EEG) using dynamic functional brain graphs. Instead of representing each trial as independent channel-level amplitudes, the study models each event-aligned EEG segment as a time-resolved network in which sensors are nodes and band-limited phase synchrony defines weighted functional edges. The central hypothesis is that μ/β-band connectivity trajectories contain discriminative information that is not fully captured by conventional band-power features or by static whole-trial connectivity summaries. The implementation uses real EEG recordings from the PhysioNet EEG Motor Movement/Imagery Dataset, constructs phase-locking-value graphs over overlapping windows, extracts compact interpretable graph descriptors, and evaluates decoding performance under subject-aware cross-validation. The empirical claim standard is intentionally conservative: dynamic graph features should only be interpreted as meaningful if they outperform both band-power and static-graph baselines under the same grouped validation protocol, show uncertainty intervals consistent with above-chance decoding, and pass non-parametric permutation testing.

**Keywords:** EEG; motor imagery; dynamic functional connectivity; phase-locking value; graph signal representation; subject-aware cross-validation; neurophysiological machine learning.

---

## 1. Research Problem and Contribution

Motor-imagery decoding is a central problem in brain-computer-interface research because imagined movement modulates sensorimotor rhythms without requiring overt motor output. Conventional pipelines often rely on frequency-domain summaries of individual EEG channels. Those features are useful, but they compress the trial into local amplitude information and may miss distributed, time-varying interactions among sensors. This project studies the complementary view that motor imagery can be represented as a dynamic functional network.

The research question is:

**Can dynamic functional graph structure in μ/β-band EEG provide a genuine, neurophysiologically plausible signal for discriminating left- and right-fist motor imagery, beyond static connectivity and conventional band-power baselines?**

The contribution is methodological and evaluative rather than merely predictive. The report contributes:

1. a reproducible pipeline for converting EEG motor-imagery trials into dynamic functional graph tensors;
2. a compact feature-design strategy grounded in interpretable graph descriptors rather than uncontrolled high-dimensional edge vectors;
3. a subject-aware validation protocol designed to reduce subject leakage and overoptimistic decoding estimates;
4. a conservative empirical decision rule requiring agreement among baselines, uncertainty intervals, permutation testing, and anatomical plausibility.

The design follows the broader network-neuroscience position that brain function is better understood through interactions among distributed neural elements than through isolated regional measurements alone (Bassett & Sporns, 2017; Bullmore & Sporns, 2009; Rubinov & Sporns, 2010).

---

## 2. Dataset and Experimental Context

The notebook uses the **PhysioNet EEG Motor Movement/Imagery Dataset** through `mne.datasets.eegbci`. The dataset was collected using the BCI2000 system and is distributed as EDF+ recordings with annotation channels (Goldberger et al., 2000; Schalk, 2009; Schalk et al., 2004). The default task selection uses imagined left- and right-fist movement runs.

| Dimension | Specification |
|---|---|
| Dataset | PhysioNet EEG Motor Movement/Imagery Dataset |
| Acquisition framework | BCI2000 |
| Recording type | EEG |
| Public participants | Up to 109 subjects |
| Sampling rate | 160 Hz |
| File format | EDF+ |
| Default subjects in notebook | `1-10` |
| Default runs | `4`, `8`, `12` |
| Decoding task | Imagined left fist versus imagined right fist |
| Event labels used | `T1` = left fist, `T2` = right fist for the selected imagery runs |
| Default epoch interval | `0.5-4.0 s` after cue |
| Default validation grouping | Subject identifier |

Raw EEG files are not committed to the repository. The notebook downloads the selected recordings through MNE-Python when executed. This design keeps the repository compact, reproducible, and compatible with responsible use of public neurophysiological data.

---

## 3. Conceptual Overview of the Pipeline

The graphical abstract summarises the complete analysis logic. Representative EEG trials are shown on the left, and the modelling pipeline proceeds through preprocessing, dynamic graph construction, graph-level feature extraction, and leakage-aware decoding. The shaded motor-imagery interval from `0.5` to `4.0 s` is used because it targets the sustained imagery period while reducing sensitivity to cue onset and post-trial transients.

| Stage | Purpose | Output |
|---|---|---|
| EEG loading and harmonisation | Download EDF+ recordings, standardise channel names, set montage, select EEG channels | Subject-indexed MNE epochs |
| Event-aligned preprocessing | Filter motor-relevant EEG, extract left/right imagery epochs, retain subject metadata | Trial tensor with labels and groups |
| Dynamic graph construction | Compute PLV connectivity in μ and β bands over sliding windows | Band-specific dynamic adjacency matrices |
| Feature engineering | Convert each graph trajectory into compact temporal graph descriptors | Trial-level feature table |
| Baseline modelling | Construct band-power and static-connectivity alternatives | Comparable feature sets |
| Statistical validation | Use grouped cross-validation, bootstrap intervals, and permutation testing | Decoding evidence with uncertainty |

This structure deliberately separates representation learning from validation. The classifier is kept simple so that any improvement can be attributed more plausibly to the representation rather than to excessive model flexibility.

---

## 4. Mathematical Formulation

Let an event-aligned EEG trial be

$$
X_i \in \mathbb{R}^{C \times T}
$$

where `C` is the number of EEG channels and `T` is the number of time samples. For each trial, the signal is filtered into motor-imagery bands and split into sliding windows:

$$
x_{i,b,w} = \mathrm{BandPass}_b(x_i[t_w:t_w+\Delta]), \qquad b \in \{\mu,\beta\}
$$

For each band and window, functional connectivity is estimated using phase-locking value:

$$
A_{cc'}^{(i,b,w)}=\left|\frac{1}{T_w}\sum_{t=1}^{T_w} e^{j(\phi_c^{(i,b,w)}(t)-\phi_{c'}^{(i,b,w)}(t))}\right|
$$

Each trial becomes a dynamic graph tensor:

$$
\mathcal{G}_i=\{G_{i,b,w}=(V,A_{i,b,w})\}_{b,w},
$$

where `V` is the fixed sensor set and `A` is a weighted adjacency matrix describing band-specific functional coupling. A fixed unsupervised graph-density rule is used for sparsification so that edge selection is not informed by class labels. This is important because graph metrics can vary with density as well as topology (van Wijk et al., 2010).

---

## 5. Methods

### 5.1 Preprocessing

The preprocessing stage is intentionally standard and auditable. For each configured subject, the notebook loads the selected EEGBCI runs, concatenates them, standardises channel names, sets a standard EEG montage, selects EEG channels, filters the data between `7` and `35 Hz`, and extracts epochs for the two imagery labels. The default sensor subset focuses on frontal-central, central, and centro-parietal electrodes, which are appropriate for sensorimotor rhythm analysis.

```python
CFG = ExperimentConfig(
    subjects=tuple(range(1, 11)),
    runs=(4, 8, 12),
    tmin=0.5,
    tmax=4.0,
    window_seconds=1.00,
    step_seconds=0.25,
    graph_density=0.25,
    n_permutations=500,
)
```

### 5.2 Dynamic Functional Connectivity

For each trial and frequency band, the signal is divided into overlapping windows. The notebook applies a zero-phase Butterworth band-pass filter and computes PLV adjacency matrices using the analytic signal obtained from the Hilbert transform. Diagonal entries are set to zero, and each graph is sparsified at a fixed density of `0.25` by retaining the strongest off-diagonal edges.

| Component | Design choice | Rationale |
|---|---|---|
| Frequency bands | μ: `8-13 Hz`; β: `13-30 Hz` | Targets canonical motor-imagery rhythms |
| Window length | `1.00 s` | Captures short temporal changes while retaining enough samples for phase estimation |
| Step size | `0.25 s` | Produces overlapping graph trajectories |
| Edge weight | Phase-locking value | Captures phase synchrony rather than amplitude alone |
| Sparsification | Fixed density, unsupervised | Reduces weak noisy edges and avoids label-informed edge selection |

### 5.3 Graph Descriptor Extraction

The feature set is compact by design. It avoids treating every possible edge as an independent predictor and instead summarises each graph using interpretable network descriptors.

| Descriptor family | Features used | Interpretation |
|---|---|---|
| Connectivity magnitude | Mean weighted connectivity; node strength | Overall coupling intensity |
| Integration | Weighted global efficiency | Potential distributed communication efficiency |
| Segregation | Weighted clustering coefficient | Local functional organisation |
| Spectral structure | Spectral radius; graph energy | Global weighted topology |
| Hemispheric structure | Left/right strength asymmetry | Sensorimotor lateralisation pattern |
| Temporal dynamics | Mean, standard deviation, maximum, slope, area under curve | Evolution of graph state during imagery |

For each metric trajectory, the notebook computes temporal summary statistics. This provides a controlled representation of dynamics without expanding the feature space into a large, opaque tensor.

### 5.4 Baselines

Two baselines define the empirical standard for interpreting the dynamic graph representation.

| Model | Feature source | Scientific question |
|---|---|---|
| Band-power baseline | Log band power for each selected channel and band | Are conventional spectral amplitude features sufficient? |
| Static graph baseline | Graph descriptors after averaging adjacency matrices across windows | Does connectivity matter only as a whole-trial average? |
| Dynamic graph model | Temporal graph-descriptor summaries from windowed PLV graphs | Does time-resolved functional topology add information? |

The dynamic model should only be considered successful if it improves over both baselines under identical grouped splits and evaluation metrics.

---

## 6. Decoding and Statistical Validation

EEG trials from the same participant are not independent. A random trial-level split can overestimate generalisation by allowing subject-specific structure to appear in both training and test data. The notebook therefore uses subject-aware validation, with participants treated as groups. When enough subjects are available, `StratifiedGroupKFold` preserves class balance while separating subjects across folds. If fewer groups are available, the notebook falls back to `GroupKFold` or stratified folds only when grouping is not possible.

The default classifier is a standardised logistic regression model with balanced class weights. This choice supports interpretability and keeps the analysis focused on representation quality. The primary metric is balanced accuracy because class counts may vary after preprocessing.

| Validation element | Implementation | Reason |
|---|---|---|
| Primary split logic | `StratifiedGroupKFold` when feasible | Controls subject leakage while preserving class balance |
| Primary metric | Balanced accuracy | Robust to imperfect class balance |
| Classifier | Logistic regression with standardisation and balanced weights | Transparent, stable baseline decoder |
| Uncertainty | Bootstrap confidence interval over fold-level scores | Quantifies sampling variability |
| Significance test | Non-parametric label permutation test | Evaluates whether performance exceeds chance under a null distribution |
| Negative controls | Baseline models and label-shuffle testing | Reduces overclaiming from leakage or chance structure |

The decision rule is:

$$
\mathrm{Evidence}_{dynamic} > \mathrm{Evidence}_{static} \quad \text{and} \quad \mathrm{Evidence}_{dynamic} > \mathrm{Evidence}_{bandpower}
$$

subject to above-chance decoding, a favourable confidence interval, a permutation-test result below the selected significance threshold, and plausible sensorimotor interpretation.

---

## 7. Result Reporting Standard

The supplied notebook is configured with `RUN_FULL_PIPELINE = False` so that the computationally expensive EEG pipeline is not executed unintentionally. Therefore, this report does **not** invent numerical decoding results. When the full pipeline is executed, the following result table should be reported directly from the notebook outputs.

| Model | Mean balanced accuracy | Standard deviation | 95% confidence interval | Permutation p-value | Interpretation |
|---|---:|---:|---:|---:|---|
| Band-power baseline | Report from notebook | Report from notebook | Report from notebook | Optional | Conventional amplitude baseline |
| Static graph baseline | Report from notebook | Report from notebook | Report from notebook | Optional | Whole-trial connectivity baseline |
| Dynamic graph model | Report from notebook | Report from notebook | Report from notebook | Report from notebook | Primary representation |

A claim that dynamic functional graphs improve motor-imagery decoding is justified only when the dynamic model exceeds both baselines under subject-aware validation and when the permutation test rejects the null model at the pre-specified threshold. If the dynamic graph model performs similarly to the baselines, the appropriate conclusion is that dynamic connectivity provides no clear incremental evidence under the current sample size and feature design.

---

## 8. Reproducibility Protocol

The notebook is the executable research artefact. To reproduce the full empirical analysis, set the execution flag to `True` and run the notebook from top to bottom.

```python
RUN_FULL_PIPELINE = True
```

The end-to-end execution cell performs the following operations:

1. downloads the configured PhysioNet EEG recordings through MNE;
2. constructs event-aligned left/right imagery epochs;
3. builds μ/β dynamic PLV graph tensors;
4. extracts dynamic graph, static graph, and band-power features;
5. evaluates all feature sets under grouped cross-validation;
6. computes bootstrap intervals and permutation-test evidence;
7. generates performance and connectivity visualisations in the `figures/` directory.

| Reproducibility control | Status |
|---|---|
| Fixed random seed | `42` |
| Public dataset | Yes |
| Raw data committed to repository | No |
| Data download path | MNE / PhysioNet interface |
| Feature construction | Deterministic after data loading |
| Label-informed feature selection | Avoided |
| Group-aware validation | Implemented |
| Figure output directory | `figures/` |

---

## 9. Interpretation and Claim Boundaries

The study should be interpreted as evidence for a representation only under strict conditions. EEG motor-imagery decoding is vulnerable to several sources of inflated performance, including subject leakage, small-sample variability, preprocessing artefacts, and class imbalance. The report therefore separates plausible representation value from unsupported performance claims.

A strong conclusion requires all of the following:

- dynamic graph features outperform both static graph and band-power baselines;
- subject-aware cross-validation is used for all models;
- confidence intervals are compatible with reliable above-chance decoding;
- permutation testing indicates that the observed performance is unlikely under shuffled labels;
- class-contrast patterns are anatomically plausible for sensorimotor imagery.

A cautious conclusion is required if these criteria are not jointly satisfied. In that case, the dynamic graph representation remains a scientifically motivated framework, but the available empirical evidence should not be overstated.

---

## 10. Limitations

| Limitation | Consequence | Mitigation |
|---|---|---|
| Default subset uses subjects `1-10` | Limited statistical power and potentially wide uncertainty intervals | Increase to `20-30+` subjects for stronger inference |
| PLV can be influenced by volume conduction | Phase synchrony may include non-neural or zero-lag coupling effects | Consider imaginary coherence, debiased weighted phase-lag index, or source-level analysis in future work |
| Sensor-space graphs are not anatomical connectomes | Edges represent functional sensor coupling, not direct neural pathways | Interpret networks as sensor-level functional graphs |
| Logistic regression is intentionally simple | May underfit complex nonlinear patterns | Treat stronger models as secondary analyses after baseline evidence is established |
| No executed numeric outputs are embedded in the supplied notebook | The report cannot state final empirical performance values without running the full pipeline | Execute the notebook and fill the result table directly from generated outputs |

---

## 11. Ethical and Responsible Use Statement

The study uses a public EEG dataset and does not attempt clinical diagnosis, identity inference, or individual-level decision-making. The analysis is intended for methodological demonstration and academic evaluation. Any downstream brain-computer-interface application would require additional subject-level validation, calibration, consent procedures, and robustness checks before real-world deployment.

---

## 12. Model Card

| Item | Description |
|---|---|
| Task | Binary motor-imagery decoding: left fist versus right fist |
| Data source | PhysioNet EEG Motor Movement/Imagery Dataset |
| Input | Event-aligned EEG epochs |
| Representation | Frequency-resolved dynamic functional brain graphs |
| Nodes | Sensorimotor EEG channels |
| Edges | Band-limited phase-locking value |
| Primary features | Temporal graph-descriptor summaries |
| Baselines | Band power; static functional graph |
| Classifier | Standardised logistic regression with balanced class weights |
| Primary metric | Balanced accuracy |
| Validation | Subject-aware cross-validation |
| Uncertainty | Bootstrap confidence intervals |
| Significance | Non-parametric permutation testing |
| Main validity risk | Subject leakage and overclaiming from small samples |
| Responsible claim | Dynamic graph evidence is accepted only if it exceeds baselines under grouped validation and passes statistical controls |

---

## 13. Repository Role of Each Artefact

| Artefact | Role |
|---|---|
| `notebook.ipynb` | Executable research workflow for loading EEG data, constructing dynamic graphs, extracting features, validating models, and generating outputs |
| `README.md` | Manuscript-style report explaining the research motivation, design, validation logic, interpretation standard, and reproducibility protocol |
| `figures/01_project_graphical_abstract.png` | Visual summary of the EEG trial examples and end-to-end modelling pipeline |
| `figures/06_empirical_performance_summary.svg` | Generated after full execution; summarises subject-aware decoding performance |
| `figures/07_empirical_mu_connectivity_contrast.svg` | Generated after full execution; visualises representative μ-band class-contrast connectivity patterns |

---

## 14. Conclusion

This project frames EEG motor-imagery decoding as a dynamic functional graph problem. The proposed representation is scientifically motivated because motor imagery is associated with sensorimotor rhythm modulation and may involve distributed temporal coordination rather than isolated channel-level amplitude changes. The implementation is deliberately conservative: it uses interpretable graph descriptors, simple linear decoding, subject-aware validation, baseline comparisons, uncertainty estimation, and permutation testing. The final claim should therefore be based not on a single accuracy value, but on whether dynamic graph evidence remains stronger than static connectivity and band-power alternatives under leakage-aware statistical evaluation.

---

## References

Bassett, D. S., & Sporns, O. (2017). Network neuroscience. *Nature Neuroscience, 20*(3), 353–364. https://doi.org/10.1038/nn.4502

Bullmore, E., & Sporns, O. (2009). Complex brain networks: Graph theoretical analysis of structural and functional systems. *Nature Reviews Neuroscience, 10*(3), 186–198. https://doi.org/10.1038/nrn2575

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall/CRC.

Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. C., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation, 101*(23), e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215

Gramfort, A., Luessi, M., Larson, E., Engemann, D. A., Strohmeier, D., Brodbeck, C., Goj, R., Jas, M., Brooks, T., Parkkonen, L., & Hämäläinen, M. S. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience, 7*, Article 267. https://doi.org/10.3389/fnins.2013.00267

Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. In G. Varoquaux, T. Vaught, & J. Millman (Eds.), *Proceedings of the 7th Python in Science Conference* (pp. 11–15).

Lachaux, J.-P., Rodriguez, E., Martinerie, J., & Varela, F. J. (1999). Measuring phase synchrony in brain signals. *Human Brain Mapping, 8*(4), 194–208. https://doi.org/10.1002/(SICI)1097-0193(1999)8:4%3C194::AID-HBM4%3E3.0.CO;2-C

Latora, V., & Marchiori, M. (2001). Efficient behavior of small-world networks. *Physical Review Letters, 87*(19), Article 198701. https://doi.org/10.1103/PhysRevLett.87.198701

Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research, 11*, 1833–1863.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Pfurtscheller, G., & Lopes da Silva, F. H. (1999). Event-related EEG/MEG synchronization and desynchronization: Basic principles. *Clinical Neurophysiology, 110*(11), 1842–1857. https://doi.org/10.1016/S1388-2457(99)00141-8

Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881

Rubinov, M., & Sporns, O. (2010). Complex network measures of brain connectivity: Uses and interpretations. *NeuroImage, 52*(3), 1059–1069. https://doi.org/10.1016/j.neuroimage.2009.10.003

Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (Version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/C28G6P

Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering, 51*(6), 1034–1043. https://doi.org/10.1109/TBME.2004.827072

van Wijk, B. C. M., Stam, C. J., & Daffertshofer, A. (2010). Comparing brain networks of different size and connectivity density using graph theory. *PLOS ONE, 5*(10), Article e13701. https://doi.org/10.1371/journal.pone.0013701

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

---

## Licence

This repository uses a dual-licence structure:

- Code, notebooks, scripts, configuration files, executable components, and original software materials are licensed under the MIT Licence. See `LICENSE.md`.
- README text, documentation, research explanations, methodological descriptions, diagrams, tables, figures, and other written or visual materials are licensed under the Creative Commons Attribution-NonCommercial 4.0 International Licence (CC BY-NC 4.0). See `LICENSE.md`.

External datasets, APIs, third-party libraries, package dependencies, academic papers, badges, images, trademarks, and source materials remain subject to their own licences and terms of use. This repository does not relicense third-party materials.