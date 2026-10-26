import numpy as np
import pandas as pd

file_3t = pd.read_csv("csv_files/eval20261019_3 (main analysis)-Table 1.csv")
file_7t = pd.read_csv("csv_files/UHR_Final-Table 1.csv")

types = ["subcortical", "juxtacortical", "leukocortical", "intracortical", "subpial"]
contrasts = ["MPRAGE", "FLR", "T2"]
scans = ["98", "113", "114","164","174"]
locations = ["frontal", "parietal", "temporal", "occipital"]


# Function: outputs a confusion matrix array comparing 7T lesion types (truth) to
# 3T classifications for one contrast.
#   Rows = true 7T lesion type
#   Columns = 3T classification of those types, plus a final "missed" column for
#     undetermined & not_visible lesions
def confusion_matrix(contrast = contrasts, types = types):
  array = np.zeros((len(types), len(types) + 1))

  #for all 173 lesions in UHR, find its lesionID, brainID, and classification
  for j in range(len(file_7t)):
    lesion_7t = file_7t.iloc[j]
    lesion_id = lesion_7t.iloc[0]
    brain_id = lesion_7t.iloc[1]
    type = str(lesion_7t.iloc[6]).strip()


    if type not in types:
       continue

    #find the match in 3T
    match = file_3t[(lesion_id == file_3t["lesionID"]) & 
      (brain_id == file_3t["brainID"]) & (contrast == file_3t["contrast"])]


    row = types.index(type)
    if len(match) > 0 and match["classification"].iloc[0] in types:
        col = types.index(match["classification"].iloc[0])
    else:
        col = len(types)

    array[row, col] += 1


  return array


#Function: Inputs: contrasts, and confusion matrix
#Output: 
# Detected sensitivity (fraction of detected over the total) for each type in each contrast 
#   i.e. For MPRAGE contrast, 59% of subcortical lesions were actually detected as a lesion
#Classified sensitivity (fraction of classified right over the total) for each type in each contrast
#   i.e. For MPRAGE contrast, 29% of subcortical lesions were actually classified as a subcortical lesion
def sensitivity(contrast = contrasts, matrix_fn = confusion_matrix):
  detected = []
  classified = []

  for c in contrast:
     cm = matrix_fn(c)
     total = cm.sum(axis=1)
     missed = cm[:, -1]

     detected.append((total - missed) / total)
     classified.append(np.diag(cm) / total)

  return np.array(detected), np.array(classified)


#Function: Inputs: contrasts, and confusion matrix
# Output: Precision (fraction of classified X and is right over the number of lesions classified as X) for each type in each contrast
# i.e. For MPRAGE contrast, of the lesions classified as subcortical, 94% were actually subcortical -> strong chance it is subcortical if raters classify subcortical
# i.e. For MRPAGE contrast, of the lesions classified as leukocortical, 0% were actually intracortical -> strong chance it is not leukocortical if raters classify as leukocortical
# i.e For FLR contrast, none were classified as intracortical, value undefined
def precision(contrast = contrasts, matrix_fn = confusion_matrix):
   prec = []
   for c in contrast:
      cm = matrix_fn(c) 
      prec.append(np.diag(cm) / cm[:, :-1].sum(axis=0))
   return np.array(prec)


 


   
   
   


      

       



   

            



