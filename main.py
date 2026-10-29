import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import cochrans_q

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


#Function: Inputs: contrasts, and matrix
#Output: 
# Detected sensitivity (fraction of detected over the total) for each type in each contrast 
#   i.e. For MPRAGE contrast, 59% of subcortical lesions were actually detected as a lesion
#Classified sensitivity (fraction of classified right over the total) for each type in each contrast
#   i.e. For MPRAGE contrast, 29% of subcortical lesions were actually classified as a subcortical lesion
def sensitivity(contrast = contrasts, matrix_fn = confusion_matrix):
  detect_sens = []
  classify_sens = []

  for c in contrast:
     cm = matrix_fn(c)
     total = cm.sum(axis=1)
     missed = cm[:, -1]

     detect_sens.append((total - missed) / total)
     classify_sens.append(np.diag(cm) / total)

  return np.array(detect_sens), np.array(classify_sens)


#Function: Inputs: contrasts, and matrix
# Output: 
# Classified specificity (fraction of detected negatives over the total negatives), for each type in each contrast
#  i.e For MRPAGE contrast, 99% of the non-subcortical lesions were not called subcortical. 
def specificity(contrast = contrasts, matrix_fn = confusion_matrix):
  #Specificity = TN / (TN - FP)
  classify_spec = []

  for c in contrast:
     cm = matrix_fn(c)
     tp = np.diag(cm)

     n = cm.shape[0]

     fp = cm[:, :n].sum(axis=0) - tp
     negatives = cm.sum() - cm.sum(axis=1)
     tn = negatives - fp 

     classify_spec.append(tn / negatives)

  return np.array(classify_spec)

#Function: Inputs: contrasts, and matrix
# Output: Precision (fraction of classified X and is right over the number of lesions classified as X) for each type in each contrast
# i.e. For MPRAGE contrast, of the lesions classified as subcortical, 94% were actually subcortical -> strong chance it is subcortical if raters classify subcortical
# i.e. For MRPAGE contrast, of the lesions classified as intracortical, 0% were actually intracortical -> strong chance it is not leukocortical if raters classify as leukocortical
# i.e For FLR contrast, none were classified as intracortical, value undefined
def precision(contrast = contrasts, matrix_fn = confusion_matrix):
   prec = []
   for c in contrast:
      cm = matrix_fn(c) 
      prec.append(np.diag(cm) / cm[:, :-1].sum(axis=0))
   return np.array(prec)


#Function: Inputs: contrasts, and matrix
#  Output: return an AUC table with values 0-1: 
#     Probability that rater gives a higher score to a randomly chosen positive case than to a randomly chosen negative case. 
def AUC(contrast = contrasts, matrix_fn = confusion_matrix):
   detect_sens, classify_sens = sensitivity(contrast, matrix_fn)
   classify_spec = specificity(contrast, matrix_fn)

   auc = (classify_sens + classify_spec) / 2

   return auc

#Function: inputs contrast and the types
#  Output: for both detected or classified: for all the lesions of a contrast give a 0 or 1 based off if achieved. 
def per_lesion(contrast, types = types, to_label = None):
   if to_label is None:
      to_label = lambda l: str(l).strip().lower()

   out = []
   for i in range(len(file_7t)):
      lesion_7t = file_7t.iloc[i]
      true_type = to_label(lesion_7t.iloc[6])
      if true_type not in types:
         continue
      match = file_3t[(file_3t["lesionID"] == lesion_7t.iloc[0]) &
                    (file_3t["brainID"] == lesion_7t.iloc[1]) &
                    (file_3t["contrast"] == contrast)]
      
      call = to_label(match["classification"].iloc[0]) if len(match) else None

      out.append({"true": true_type,
                "detected": int(call in types),
                "classified": int(call == true_type)})

      
   return pd.DataFrame(out)


#Function: input the outcome as "detected" or "classified", **kwargs for binary analysis
#  Output: statistical analysis Cochran's Q: 
#     Q statistic: how big and how consistent the differences between contrasts are, across the lesions.
#     p value: how likely is it to see differences between contrasts purely due to chance
#     total detected/classified for each contrast
def p_value(outcome = "detected", **kwargs):
   det = pd.DataFrame({c: per_lesion(c, **kwargs)[outcome] for c in contrasts})

   totals = []
   for c in contrasts:
      col = det[c]
      totals.append(sum(col))


   result = cochrans_q(det.values)

   return result.statistic, result.pvalue, totals




   
   
   


      

       



   

            



