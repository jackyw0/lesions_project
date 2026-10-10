import numpy as np
import pandas as pd

file_3t = pd.read_csv("csv_files/eval20261019_3 (main analysis)-Table 1.csv")
file_7t = pd.read_csv("csv_files/UHR_Final-Table 1.csv")

cortical_types = {"juxtacortical", "leukocortical", "intracortical", "subpial"}

contrasts = ["MPRAGE", "FLR", "T2"]

def to_binary(label):
  t = str(label).strip()
  if t == "subcortical":
    return "subcortical"
  if t in cortical_types:
    return "cortical"
  else:
    return None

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


for c in contrasts:
    print(c)
    print(pd.DataFrame(cortical_binary(c), index=["subcortical", "cortical"],
      columns=["subcortical", "cortical", "missed"]).astype(int), "\n")