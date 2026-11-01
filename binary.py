import numpy as np
import pandas as pd
from main import file_3t, file_7t, contrasts


#Define cortical types as the types that involve the cortex (all besides subpial)
cortical_types = {"juxtacortical", "leukocortical", "intracortical", "subpial"}

#Function: Input the type of lesion
#Output: 'subcortical' if type is classified as 'subcortical', 'cortical' for other types, and None otherwise 
def to_binary(label):
  t = str(label).strip()
  if t == "subcortical":
    return "subcortical"
  if t in cortical_types:
    return "cortical"
  else:
    return None

#Function: Inputs: contrasts, and the binary types
#Output: 2x3 confusion matrix comparing 7T lesion type (truth) to the 3T
# classification for one contrast, with lesion types collapsed to subcortical vs cortical
def cortical_binary(contrast = contrasts, types = ("subcortical", "cortical")):
  types = list(types)
  cm = np.zeros((len(types), len(types) + 1))

  for j in range(len(file_7t)):
    lesion_7t = file_7t.iloc[j]
    true_type = to_binary(lesion_7t.iloc[6])
    if true_type is None:
      continue

    match = file_3t[(file_3t["lesionID"] == lesion_7t.iloc[0]) &
                      (file_3t["brainID"] == lesion_7t.iloc[1]) &
                      (file_3t["contrast"] == contrast)]
    call = to_binary(match["classification"].iloc[0]) if len(match) else None

    row = types.index(true_type)
    
    if call in types:
      col = types.index(call) 
    else:
      col = 2
      
    cm[row, col] += 1

  return cm


