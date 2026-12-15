# CONFIG FILE

# Name of the experiment (a name for the results folder)
experiment_name= "chimera_mn"

# Directory where sequencing data is stored (see README for details)
sequencing_data_dir= "/n/netscratch/desai_lab/Lab/joao/"
cytometry_data_dir= "/n/desai_lab/everyone/joao/chimera/facs_data/" # CHANGE

# Metadata files (see README for details)
sample_table_filename= "metadata/sample_info.tsv"
replicate_table_filename= "metadata/replicate_info.tsv"

# --------------------------
# Sequence info
# --------------------------

# Provide the ancestral '0' sequence and the evolved '1' sequence, in this case
# the SARS-Cov-2 Wuhan-1 and omicron spike RBD. This is not the amplicon, but rather
# just the sequence of the gene of interest. The amino acid numbering starts at the
# specified residue number below.
sequence_begins_with_residue= 300
ancestral_seq= "TGCAAAGCCTCCGGTGGTACCTTTTCTTCCTACGCCATAAGCTGGGTAAGGCAGGCCCCGGGTCAGGGCTTGGAGTGGATGGGCGGCATCATCCCCATATTCGGCACCGCGAATTATGCACAGAAATTTCAAGGGAGAGTAACGATCACCGCGGACAAGAGCACTTCCACAGCTTACATGGAACTGAGCAGTCTGAGATCTGAAGATACAGCAGTCTACTACTGTGCACGACACGGTAACTACTACTACTATTACGGTATGGATGTCTGGGGTCAAGGC"
descendant_seq= "TGCAAAGCCTCCGGTGGTcctagcaacaatTACGCCATAAGCTGGGTAAGGCAGGCCCCGGGTCAGGGCTTGGAGTGGATGGGCGGCATCtcgCCCATATTCGGCtctactgccTATGCACAGAAATTTCAAGGGAGAGTAACGATCACCGCGGACatattcACTaatACAgtaTACATGGAACTGAGCAGTCTGAGATCTGAAGATACAGCAGTCTACTACTGTgctaagcatatgggctatcaattaagagagacgatggatgtcTGGGGTCAAGGC"
descendant_seq2= "TGCAAAGCCTCCGGTGGTACCTTTcggTCCTACGCCATAAGCTGGGTAAGGCAGGCCCCGGGTCAGGGCTTGGAGTGGATGGGCGGCATCATCCCCATATTCGGCACCGCGaaaTATGCACAGAAATTTCAAGGGAGAGTAACGATCACCGCGGACgatAGCACTggaACAGCTTACATGGAACTGAGCAGTCTGAGATCTGAAGATACAGCAGTCTACTACTGTGCACGACACGGTAACTACTACTACTATTACGGTATGGATGTCTGGGGTCAAGGC"


# The pipeline automatically detects the mutations present in the gene sequences,
# but for good measure, they are explicitly listed here. The scripts will throw
# an error if this information is not consistent
# FIX
mutation_names=  ["T29P", "F30S", "S35N", "S35R", "S36N", "I57S", "T64S", "A65T", "N66A", "N66K", "K82I", "K82D", "S83F", "S85N", "S85G", "A87V", "R106K", "G108M", "N109G", "Y111Q", "Y112L", "Y113R", "Y114E", "G115T"]

num_mutations= 20


# --------------------------
# Data processing
# --------------------------

debug_mode= True
max_reads_per_file_if_debugging= 50

num_substitutions_tolerated_in_inline_idx= 2
num_substitutions_tolerated_per_ten_bp= 1
are_indels_tolerated_in_primers= True

# parameters for the Kd inference
bounds_log10Kd_min= -11
bounds_log10Kd_max= -4
bounds_A_min_old= 100
bounds_A_max_old= 1000000
bounds_B_min_old= 1
bounds_B_max_old= 100000
min_number_counts= 50

# parameters for the Kd cleanup
sigma_max= 1
r2_min= 0.8
max_log10Kd= 12
min_log10Kd= 7

# The plotting codes often throw bugs so here's a flag to just skip it
do_plots= True
