import numpy as np
import pandas as pd

file_3t = pd.read_csv("csv_files/eval20261019_3 (main analysis)-Table 1.csv")
file_7t = pd.read_csv("csv_files/UHR_Final-Table 1.csv")

true_types = ["subcortical", "juxtacortical", "leukocortical", "intracortical", "subpial"]

contrasts = ["MPRAGE", "FLR", "T2"]


def confusion_matrix(contrast = contrasts, types = true_types):
  #make array of values of confusion matrix table, 
  array = np.zeros((len(types), len(types) + 1))

  #for all 173 lesions in UHR, find its lesionID, brainID, and classification
  for j in range(len(file_7t)):
    lesion_7t = file_7t.iloc[j]
    lesion_id = lesion_7t.iloc[0]
    brain_id = lesion_7t.iloc[1]
    true_type = str(lesion_7t.iloc[6]).strip()


    if true_type not in types:
       continue

    #find the match in 3T
    match = file_3t[(lesion_id == file_3t["lesionID"]) & 
      (brain_id == file_3t["brainID"]) & (contrast == file_3t["contrast"])]


    row = types.index(true_type)
    if len(match) > 0 and match["classification"].iloc[0] in types:
        col = types.index(match["classification"].iloc[0])
    else:
        col = len(types)

    array[row, col] += 1



  return array


# for contrast in contrasts:
#     cm = confusion_matrix(contrast)
#     print(contrast)
#     print(pd.DataFrame(cm, index=true_types, columns=true_types + ["missed"]).astype(int))
#     print()



#Of the X real [type] lesions, how many did each 3T contrast evaluate as X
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

# detect, classify = sensitivity()
# print("Detection sensitivity")
# print(pd.DataFrame(detect, index=contrasts, columns=true_types).round(2))
# print("\nClassification sensitivity")
# print(pd.DataFrame(classify, index=contrasts, columns=true_types).round(2))


#Of the X lesions that [contrast] called [type], how many actually were that [type]
def precision(contrast = contrasts, matrix_fn = confusion_matrix):
   prec = []
   for c in contrast:
      cm = matrix_fn(c) 
      prec.append(np.diag(cm) / cm[:, :-1].sum(axis=0))
   return np.array(prec)

# p = precision() 
# print("Precison Table")
# print(pd.DataFrame(p, index = contrasts, columns = true_types).round(2))

 


   
   
   


      

       



   

            



