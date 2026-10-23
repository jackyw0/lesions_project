import numpy as np
import pandas as pd

file_3t = pd.read_csv("csv_files/eval20261019_2-Table 1.csv")
file_3t = file_3t[(file_3t["brainID"] == 164) & (file_3t["lesionID"] % 2 == 0)]

contrasts = ["MPRAGE", "FLR", "T2"]

def rater_analysis(contrasts = contrasts, file = file_3t):
  agreement = np.zeros((len(contrasts), 4), dtype=int)

  for i in range(len(contrasts)):
      sub = file[file["contrast"] == contrasts[i]].copy()
      sub["classification"] = (sub["classification"].astype(str).str.strip().str.lower()
                              .replace("nan", np.nan))

      # rows = lesions, columns = the 4 users
      wide = sub.pivot_table(index="lesionID", columns="user",
                            values="classification", aggfunc="first")

      #print(f"{contrasts[i]}: {len(wide)} lesions, users = {list(wide.columns)}")

      for _, lesion in wide.iterrows():
          top = lesion.value_counts().max()
          agreement[i, top - 1] += 1

  total = np.sum(agreement)
  total_column = np.sum(agreement, axis=0)
  frac = total_column/total

  print(pd.DataFrame(agreement, index=contrasts,
                   columns=["1 of 4", "2 of 4", "3 of 4", "4 of 4"]))

  print(frac)

  return agreement, frac



