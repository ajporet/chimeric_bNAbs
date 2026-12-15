import pandas as pd
import scipy as sp 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import itertools

num=3

df=pd.read_csv('fragment{}_out.csv'.format(num))
upstream='GCGATCGACGGTCTCC'
downstream='GGAGACCCGGCAGC'

codons=[]

for i,row in df[['codon','codon1','codon2']].iterrows():
    l=list(row)
    l2=[i for i in l if pd.notnull(i)]
    codons.append(l2)


all_possibility = list(itertools.product(*codons))


alloligos=[upstream+''.join(i)+downstream for i in all_possibility]
seqnums = [str(num)+'.'+str(i) for i in list(range(1,len(alloligos)+1))]

pd.DataFrame({'oligo name':seqnums,'sequence':alloligos}).to_csv('oligos_{}.csv'.format(num),index=False)


'''

>>> import itertools
>>> list_of_lists = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
>>> all_possibility = list(itertools.product(*list_of_lists))
>>> print(all_possibility)
[(1, 4, 7), (1, 4, 8), (1, 4, 9), (1, 5, 7), (1, 5, 8), (1, 5, 9), (1, 6, 7), (1, 6, 8),
 (1, 6, 9), (2, 4, 7), (2, 4, 8), (2, 4, 9), (2, 5, 7), (2, 5, 8), (2, 5, 9), (2, 6, 7),
 (2, 6, 8), (2, 6, 9), (3, 4, 7), (3, 4, 8), (3, 4, 9), (3, 5, 7), (3, 5, 8), (3, 5, 9),
 (3, 6, 7), (3, 6, 8), (3, 6, 9)]

'''