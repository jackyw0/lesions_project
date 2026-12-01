import numpy as np
import pandas as pd

from itertools import combinations
from statsmodels.stats.contingency_tables import mcnemar, cochrans_q
from statsmodels.stats.multitest import multipletests
from scipy.stats import fisher_exact, chi2_contingency, kruskal, mannwhitneyu


file_3t = pd.read_csv("csv_files/eval20261019_3 (main analysis)-Table 1.csv")
file_3t["contrast"] = file_3t["contrast"].replace("FLR", "FLAIR")   # data says FLR; rename to FLAIR
file_7t = pd.read_csv("csv_files/UHR_Final-Table 1.csv")

true_types = ["subcortical", "juxtacortical", "leukocortical", "intracortical", "subpial"]
contrasts = ["MPRAGE", "FLAIR", "T2"]
scans = ["98", "113", "114","164","174"]
locations = ["frontal", "parietal", "temporal", "occipital"]


# Function: outputs a confusion matrix array comparing 7T lesion types (truth) to
# 3T classifications for one contrast.
#   Rows = true 7T lesion type
#   Columns = 3T classification of those types, plus a final "missed" column for
#     undetermined & not_visible lesions
def confusion_matrix(contrast = contrasts, types = true_types):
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
  #Specificity = TN / (TN + FP)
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

#Function: precision for each lesion type on each contrast
#   Precision = of the lesions the rater CALLED type X, the fraction that truly are X (7T)
#   i.e. For MPRAGE, of the 16 lesions called subcortical, 15 (94%) were truly subcortical
#   "–" = the rater never called any lesion that type on that contrast (0/0, undefined)
#   show_counts: True  -> cells are text "0.94 (15/16)"  (correct calls / total calls of that type)
#                False -> cells are numbers (0.94)
#  Output: DataFrame, rows = contrasts, columns = types labeled with n (number of 7T lesions of that type)
def precision(contrast = contrasts, matrix_fn = confusion_matrix, types = true_types, show_counts = True):
   rows = {}
   for c in contrast:
      cm = matrix_fn(c)
      correct = np.diag(cm)                    # called X and truly X
      called = cm[:, :-1].sum(axis=0)          # all lesions called X
      with np.errstate(divide="ignore", invalid="ignore"):
         prec = correct / called

      if show_counts:
         rows[c] = ["–" if k == 0 else f"{p:.2f} ({int(r)}/{int(k)})"
                    for p, r, k in zip(prec, correct, called)]
      else:
         rows[c] = prec

   n = matrix_fn(contrast[0]).sum(axis=1).astype(int)     # 7T lesions per type
   return pd.DataFrame(rows, index=[f"{t} (n={k})" for t, k in zip(types, n)]).T


#Function: Inputs: contrasts, and matrix
#  Output: return an AUC table with values 0-1: 
#     Probability that rater gives a higher score to a randomly chosen positive case than to a randomly chosen negative case. 
def AUC(contrast = contrasts, matrix_fn = confusion_matrix):
   detect_sens, classify_sens = sensitivity(contrast, matrix_fn)
   classify_spec = specificity(contrast, matrix_fn)

   auc = (classify_sens + classify_spec) / 2

   return auc



#COMPARING CONTRASTS
#Function: compares the 3 contrasts on the same lesions, for detection and classification
#   For each 7T lesion and each contrast, records 1/0 for:
#     detected   - 3T gave it any lesion type
#     classified - 3T gave it the correct type
#   Step 1 - Cochran's Q: do the 3 contrasts differ at all? (paired: same lesions on every contrast)
#   Step 2 - pairwise exact McNemar, Holm-corrected over the 3 pairs: which pairs differ?
#   types, to_label: leave as default for 5 types; use binary_types and to_binary for binary
#   show_n: True adds the number of lesions to the contrast labels, e.g. "MPRAGE (n=173)"
#  Output:
#   overall_results - rows = detected / classified; columns = rate per contrast (0-1), Q, p
#   pair_results    - rows = detected p, detected p_holm, classified p, classified p_holm;
#                     columns = each pair of contrasts
#   p value: if the contrasts truly performed equally, the chance of seeing differences
#            at least this large. Use p_holm for the pairwise tests (3 tests were run).
def compare_contrasts_cochran(types = true_types, to_label = None, show_n = True):
   # 1. One row per lesion, one column per contrast (per_lesion keeps the same lesion order)
   detected = pd.DataFrame({c: per_lesion(c, types=types, to_label=to_label)["detected"] for c in contrasts})
   classified = pd.DataFrame({c: per_lesion(c, types=types, to_label=to_label)["classified"] for c in contrasts})

   # labels, with or without n
   n = len(detected)
   label = {c: f"{c} (n={n})" if show_n else c for c in contrasts}

   overall = {}
   pairs = {}
   pair_names = list(combinations(contrasts, 2))
   pair_labels = [f"{a} vs {b}" for a, b in pair_names]

   for name, table in [("detected", detected), ("classified", classified)]:
      # 2. Cochran's Q across all 3 contrasts
      result = cochrans_q(table.values)
      overall[name] = {**{label[c]: table[c].mean() for c in contrasts},
                       "Q": result.statistic, "p": result.pvalue}

      # 3. Pairwise exact McNemar, Holm-corrected
      raw_p = []
      for a, b in pair_names:
         t = pd.crosstab(table[a], table[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
         raw_p.append(mcnemar(t.values, exact=True).pvalue)
      holm_p = multipletests(raw_p, method="holm")[1]
      pairs[f"{name} p"] = dict(zip(pair_labels, raw_p))
      pairs[f"{name} p_holm"] = dict(zip(pair_labels, holm_p))

   overall_results = pd.DataFrame(overall).T
   pair_results = pd.DataFrame(pairs).T      # rows = p / p_holm, columns = pairs
   return overall_results, pair_results



#COMPARE LESION TYPES
#Function: compares the 5 lesion types with all 3 contrasts grouped together
#   Each lesion gets one score per outcome = fraction of the 3 contrasts where it was
#   detected / classified (0, 1/3, 2/3, 1). Averaging these within a type gives the
#   pooled rate (e.g. subcortical detection 57.5%).
#   Step 1 - Kruskal-Wallis: do the scores differ across types at all?
#   Step 2 - pairwise Mann-Whitney U, Holm-corrected over the 10 pairs: which pairs differ?
#   show_n: True adds the number of lesions of each type to the labels, e.g. "subcortical (n=51)"
#  Output:
#   overall_results - rows = detected / classified; columns = rate per type, H, p
#   pair_results    - rows = detected p, detected p_holm, classified p, classified p_holm;
#                     columns = each pair of types
def compare_types_kruskal(types = true_types, to_label = None, show_n = True):
   # 1. One row per lesion per contrast, with a lesion number that matches across contrasts
   rows = []
   for c in contrasts:
      r = per_lesion(c, types=types, to_label=to_label)
      r["lesion"] = range(len(r))      # per_lesion always goes through file_7t in the same order
      rows.append(r)
   all_contrasts = pd.concat(rows)

   # labels, with or without n
   n = rows[0]["true"].value_counts()
   label = {t: f"{t} (n={n[t]})" if show_n else t for t in types}

   overall = {}
   pairs = {}
   pair_names = list(combinations(types, 2))
   pair_labels = [f"{label[a]} vs {label[b]}" for a, b in pair_names]

   for name in ["detected", "classified"]:
      # 2. Average each lesion over the 3 contrasts
      scores = all_contrasts.groupby(["lesion", "true"])[name].mean().reset_index()
      groups = {t: scores.loc[scores["true"] == t, name] for t in types}

      # 3. Kruskal-Wallis across all types
      H, p = kruskal(*groups.values())
      overall[name] = {**{label[t]: groups[t].mean() for t in types}, "H": H, "p": p}

      # 4. Pairwise Mann-Whitney, Holm-corrected
      raw_p = [mannwhitneyu(groups[a], groups[b]).pvalue for a, b in pair_names]
      holm_p = multipletests(raw_p, method="holm")[1]
      pairs[f"{name} p"] = dict(zip(pair_labels, raw_p))
      pairs[f"{name} p_holm"] = dict(zip(pair_labels, holm_p))

   overall_results = pd.DataFrame(overall).T
   pair_results = pd.DataFrame(pairs).T      # rows = p / p_holm, columns = pairs
   return overall_results, pair_results


#Function: one row per 7T lesion for one contrast
#   true       - the 7T lesion type
#   detected   - 1 if 3T gave it any lesion type, else 0
#   classified - 1 if 3T gave it the correct type, else 0
#   types, to_label: leave as default for 5 types; use binary_types and to_binary for binary
def per_lesion(contrast, types = true_types, to_label = None):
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




   


   


      

       



   

            



