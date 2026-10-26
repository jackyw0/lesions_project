import numpy as np
from main import file_3t


file_3t_164evens = file_3t[(file_3t["brainID"] == 164) & (file_3t["lesionID"] % 2 == 0)]

contrasts = ["MPRAGE", "FLR", "T2"]

def rater_analysis(contrasts = contrasts, file = file_3t_164evens):
  agreement = np.zeros((len(contrasts), 4), dtype=int)

  for i in range(len(contrasts)):
      sub = file[file["contrast"] == contrasts[i]].copy()
      sub["classification"] = (sub["classification"].astype(str).str.strip().str.lower()
                              .replace("nan", np.nan))

      # rows = lesions, columns = the 4 users
      wide = sub.pivot_table(index="lesionID", columns="user",
                            values="classification", aggfunc="first")


      for _, lesion in wide.iterrows():
          top = lesion.value_counts().max()
          agreement[i, top - 1] += 1

  total = np.sum(agreement)
  total_column = np.sum(agreement, axis=0)
  frac = total_column/total


  return agreement, frac



