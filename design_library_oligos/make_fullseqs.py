import pandas as pd
import scipy as sp 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import itertools

dfs=[]
for num in [1,2,3]:
    dfs+=[pd.read_csv('fragment{}_out.csv'.format(num))]

dff=pd.concat(dfs)
print(dff)

seq1=''.join(list(dff['codon']))

seq2_l=[]
seq3_l=[]
for i,row in dff.iterrows():
    if pd.isnull(row['codon1']):
        seq2_l.append(row['codon'])
    else:
        seq2_l.append(row['codon1'].lower())
    if pd.isnull(row['codon2']):
        seq3_l.append(row['codon'])
    else:
        seq3_l.append(row['codon2'].lower())

seq2=''.join(seq2_l)
seq3=''.join(seq3_l)

print(seq1,seq2,seq3)