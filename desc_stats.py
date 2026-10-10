import pandas as pd 
import numpy as np




filename = "csv_files/UHR_Final-Table 1.csv"
df = pd.read_csv(filename)
df = df[df["Brain"] != 96]

scans = ["98", "113", "114","164","174"]
types = ["subcortical", "juxtacortical", "leukocortical", "intracortical", "subpial"]
locations = ["frontal", "parietal", "temporal", "occipital"]

def total_lesions(df = df):
  return len(df)


def lesion_type_v_scan(df = df, scans = scans, types = types):
  table_values = np.zeros((len(types), len(scans)), dtype=int)

  for i in range(len(df)):
    type = str(df["type"].iloc[i]).strip()
    scan = str(df["Brain"].iloc[i]).strip()

    for j in range(len(types)):
      for k in range(len(scans)):
        if (type == types[j] and scan == scans[k]):
          table_values[j, k] += 1

  return table_values

def lesion_type_v_location(df = df, locations = locations, types = types,):
  table_values = np.zeros((len(types), len(locations)), dtype=int)

  for i in range(len(df)):
      type = str(df["type"].iloc[i]).strip()
      location = str(df["lobe: frontal, parietal, temporal, occipital (cingulate, insula)"].iloc[i]).strip()
  
      for j in range(len(types)):
        for k in range(len(locations)):
          if (type == types[j] and location == locations[k]):
            table_values[j, k] += 1
  
  return table_values
  




  

          



