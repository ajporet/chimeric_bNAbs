# Contingency in the evolution of broadly neutralizing anti-influenza antibodies

This repository contains code and analyses supporting the manuscript **“Contingency in the evolution of broadly neutralizing anti-influenza antibodies.”**

**DOI:** TBD

Authors: Alexandra J. Poret^, Joao A. Ascensao^, Thomas Dupic, Alief Moulana, Jeffrey Chang, Tatiana Ruiz-Bedoya, Daniel P. Newton, Angela M. Phillips, and Michael M. Desai

^ A.J.P. and J.A.A. contributed equally to this work.


## Abstract

Broadly neutralizing antibodies (bNAbs) against the influenza hemagglutinin (HA) stem can protect against diverse viral strains but are rarely elicited by infection or vaccination. Here, we focus on two similar anti-HA bNAbs, CR9114 and CR6261, which share the IGHV1-69/IGHJ6 germline genes and bind the same HA stem epitope but differ in breadth. CR6261 neutralizes only group 1 influenza A, while CR9114 also binds group 2 influenza A and some influenza B strains. Despite their germline and structural similarity, it is unclear why CR9114 is more broadly neutralizing than CR6261.

To investigate whether increased breadth is due to differing HCDR3s, specific somatic mutations, or some combination of both, we constructed a library of 40,000 chimeric antibodies by exchanging the HCDR3s and somatic mutations of these two lineages on their shared germline background. We then used Tite-Seq to measure binding affinity against two group 1 HAs (H1 and H9) and one group 2 HA (H3). These high-throughput affinity measurements reveal that strong affinity within group 1 can be attained on either HCDR3 through many combinations of mutations from both lineages, though mutations typically confer larger benefits on their native HCDR3. By contrast, binding to H3 requires the CR9114 HCDR3 as well as a specific set of epistatically interacting mutations in all but a few cases. Our results suggest that group 1 breadth can evolve through many routes in the IGHV1-69/IGHJ6 germline background, whereas extending breadth to group 2 requires both a compatible HCDR3 and a constrained set of mutations.

## Repository structure

- `figure_1/`–`figure_5/` — Figure-specific scripts, analyses, and figure outputs. 
- `SI_figures/` — Supplementary-figure scripts, analyses, and outputs.
- `process_sequencing_fit_Kds/` — Sequencing-data processing, replicate-correlation analyses, variant filtering, and Kd-inference scripts.
- `run_tobit_model/` — Tobit-model fitting and related qc.
- `analyze_cocrystal_structure/` — Structural analyses + figures and PyMOL scripts.
- `design_library_oligos/` — Oligonucleotide and library-design files .
- `TITESeq_sort_gates/` — Tite-Seq sort-gate analysis PDFs and an archive of gate outputs.
- `plotting_scripts/` — Shared plotting utilities, variables, and style files.
- `chimeric_bnabs.yml` — Conda environment for all analysis.


## Data and regeneration notes

Several large derived data files and simulation results are not included in the repository. Regenerate them using the indicated scripts and dependencies:

1. Generate the cleaned antigen datasets with  
   `process_sequencing_fit_Kds/replicate_correlation_graphs/replicate_correlation_graphs.py`:
   - `process_sequencing_fit_Kds/filter_variant_data/H1_cleaned_data_oct_25.tsv`
   - `process_sequencing_fit_Kds/filter_variant_data/H3_cleaned_data_oct_25.tsv`
   - `process_sequencing_fit_Kds/filter_variant_data/H9_cleaned_data_oct_25.tsv`

2. Generate the annotated chimera dataset with  
   `process_sequencing_fit_Kds/filter_variant_data/remove_nonbinders.py`. This step uses the H1/H3/H9 cleaned data. The resultant chimera_annotated_data file should be copied into two locations below:
   - `process_sequencing_fit_Kds/replicate_correlation_graphs/chimera_annotated_data.tsv`
   - `plotting_scripts/chimera_annotated_data.tsv`

3. Regenerate the following simulation results for Figure 4 figure_4/using simulations_figure_4_v2.py:
   - `figure_4/evosim_results_20_0.5.pkl`
   - `figure_4/evosim_results_1000_1.pkl`
   - `figure_4/evosim_results_100000_100000.pkl`

Some analyses include SLURM scripts intended for a cluster environment. Code was cleaned up and figures were formatted with help from generative AI.
