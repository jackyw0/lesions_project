import numpy as np
from main import scans, true_types, locations, file_7t


#Function: output the number of total UHR lesions; input: csv file of UHR lesions 
def total_lesions(file = file_7t):
  return len(file)


#Function: outputs an array of lesion values, sorted by type (i.e. juxtacortical) in rows, and scan (i.e. 164) in columns.
#Input the csv file, the vector of scans, and the vector of types. 
def lesion_type_v_scan(file = file_7t, scans = scans, types = true_types):
  table_values = np.zeros((len(types), len(scans)), dtype=int)

  for i in range(len(file)):
    type = str(file["type"].iloc[i]).strip()
    scan = str(file["Brain"].iloc[i]).strip()

    for j in range(len(types)):
      for k in range(len(scans)):
        if (type == types[j] and scan == scans[k]):
          table_values[j, k] += 1

  return table_values

#Function: outputs an array of lesion values, sorted by type (i.e. juxtacortical) in rows, and location (i.e. frontal) in columns.
#Input the csv file, the vector of locations, and the vector of types. 
def lesion_type_v_location(file = file_7t, locations = locations, types = true_types,):
  table_values = np.zeros((len(types), len(locations)), dtype=int)

  for i in range(len(file)):
      type = str(file["type"].iloc[i]).strip()
      location = str(file["lobe: frontal, parietal, temporal, occipital (cingulate, insula)"].iloc[i]).strip()
  
      for j in range(len(types)):
        for k in range(len(locations)):
          if (type == types[j] and location == locations[k]):
            table_values[j, k] += 1
  
  return table_values
  




  

          



