import numpy as np
import pandas as pd

from itertools import combinations
from statsmodels.stats.contingency_tables import mcnemar, cochrans_q
from statsmodels.stats.multitest import multipletests
from scipy.stats import fisher_exact, chi2_contingency


file_3t = pd.read_csv("csv_files/eval20261019_3 (main analysis)-Table 1.csv")
file_7t = pd.read_csv("csv_files/UHR_Final-Table 1.csv")

true_types = ["subcortical", "juxtacortical", "leukocortical", "intracortical", "subpial"]
contrasts = ["MPRAGE", "FLR", "T2"]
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

#Function: Inputs: contrasts, and matrix
# Output: Precision (fraction of classified X and is right over the number of lesions classified as X) for each type in each contrast
# i.e. For MPRAGE contrast, of the lesions classified as subcortical, 94% were actually subcortical -> strong chance it is subcortical if raters classify subcortical
# i.e. For MRPAGE contrast, of the lesions classified as intracortical, 0% were actually intracortical -> strong chance it is not intracortical if raters classify as intracortical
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




#Function: compares the 3 contrasts on the same lesions, for detection and classification
#   For each 7T lesion and each contrast, records 1/0 for:
#     detected   - 3T gave it any lesion type
#     classified - 3T gave it the correct type
#   types, to_label: leave as default for 5 types; use binary_types and to_binary for binary
#  Output:
#   results      - Cochran's Q, one row per outcome: counts per contrast, Q statistic, p-value
#                  (do the 3 contrasts differ at all?)
#   pair_results - McNemar, one row per pair of contrasts: raw and Holm-corrected p-values
#                  (which pairs differ?)
#   p value: if the contrasts truly performed equally, the chance of seeing differences
#            at least this large. Use p_holm for the pairwise tests (3 tests were run).
def cochran_q_test(types = true_types, to_label = None):
   if to_label is None:
      to_label = lambda l: str(l).strip().lower()

   # 1. Build 0/1 results for every lesion on every contrast
   detected = {c: [] for c in contrasts}
   classified = {c: [] for c in contrasts}

   for i in range(len(file_7t)):
      lesion_7t = file_7t.iloc[i]
      true_type = to_label(lesion_7t.iloc[6])
      if true_type not in types:
         continue

      for c in contrasts:
         match = file_3t[(file_3t["lesionID"] == lesion_7t.iloc[0]) &
                         (file_3t["brainID"] == lesion_7t.iloc[1]) &
                         (file_3t["contrast"] == c)]
         call = to_label(match["classification"].iloc[0]) if len(match) else None

         detected[c].append(int(call in types))
         classified[c].append(int(call == true_type))

   # 2. Run the tests for each outcome
   rows = {}
   pairs = {}
   for name, data in [("detected", detected), ("classified", classified)]:
      table = pd.DataFrame(data)       # rows = lesions, columns = contrasts

      # Cochran's Q: do all 3 contrasts differ?
      result = cochrans_q(table.values)
      row = table.sum().to_dict()
      row["Q"] = result.statistic
      row["p"] = result.pvalue
      rows[name] = row

      # McNemar: which pairs differ?
      pair_names = list(combinations(contrasts, 2))
      raw_p = []
      for a, b in pair_names:
         t = pd.crosstab(table[a], table[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
         raw_p.append(mcnemar(t.values, exact=True).pvalue)
      holm_p = multipletests(raw_p, method="holm")[1]

      for (a, b), p, ph in zip(pair_names, raw_p, holm_p):
         key = f"{a} vs {b}"
         pairs.setdefault(key, {})
         pairs[key][f"{name} p"] = p
         pairs[key][f"{name} p_holm"] = ph

   # 3. Collect into tables
   results = pd.DataFrame(rows).T
   pair_results = pd.DataFrame(pairs).T

   return results, pair_results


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


from scipy.special import gammaln

# Helper: log of "a choose b" (works on arrays; logs avoid overflow with big numbers)
def _log_comb(a, b):
   return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)

# Helper: Fisher-Freeman-Halton exact test for a (types x 2) table of [success, fail]
#   Exact version of chi-square: lists every table with the same type totals and the
#   same total successes, and sums the probabilities of tables as or less likely than
#   the observed one. No large-sample assumption, so zero/small cells are fine.
def ffh_exact(table):
   table = np.asarray(table, dtype=int)
   success = table[:, 0]
   n = table.sum(axis=1)                       # lesions per type
   K, N = success.sum(), n.sum()               # total successes, total lesions
   lp_obs = _log_comb(n, success).sum() - _log_comb(N, K)

   # build all possible success splits row by row (pruning sums that exceed K)
   s, lp = np.array([0]), np.array([0.0])
   for ni in n[:-1]:
      k = np.arange(ni + 1)
      s = (s[:, None] + k).ravel()
      lp = (lp[:, None] + _log_comb(ni, k)).ravel()
      keep = s <= K
      s, lp = s[keep], lp[keep]
   last = K - s                                # last row gets whatever is left
   keep = last <= n[-1]
   lp = lp[keep] + _log_comb(n[-1], last[keep]) - _log_comb(N, K)

   return min(1.0, np.exp(lp[lp <= lp_obs + 1e-7]).sum())

# Helper: Cramer's V effect size (0 = type doesn't matter, 1 = type fully determines outcome)
def cramers_v(table):
   table = np.asarray(table, dtype=float)
   N = table.sum()
   expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / N
   if (expected == 0).any():                   # e.g. nothing detected at all
      return np.nan
   chi2 = ((table - expected) ** 2 / expected).sum()
   return np.sqrt(chi2 / (N * (min(table.shape) - 1)))


#Function: compares the 5 lesion types within each contrast
#   Step 1 - Fisher-Freeman-Halton exact test: do detection/classification rates
#            differ across the types at all? (exact, so valid with small/zero cells)
#   Step 2 - pairwise Fisher's exact (two-sided), Holm-corrected over the 10 pairs:
#            which pairs of types differ?
#   outcome = "detected" or "classified"
#  Output:
#   overall_results - one row per contrast: rate for each type, effect size, p-value
#   pair_results    - one row per pair of types, one column per contrast: Holm-corrected p-values
def compare_types(outcome = "detected", types = true_types, to_label = None):
   overall_rows = {}
   pair_rows = {}
   pair_names = list(combinations(types, 2))

   for c in contrasts:
      r = per_lesion(c, types=types, to_label=to_label)

      success = r.groupby("true")[outcome].sum().reindex(types)
      total = r.groupby("true")[outcome].count().reindex(types)
      fail = total - success
      table = np.column_stack([success, fail])

      # Step 1: overall test
      #   2 types -> Fisher's exact (also gives an odds ratio)
      #   3+ types -> Fisher-Freeman-Halton exact (Fisher's exact extended to 3+ groups)
      if len(types) == 2:
         stat, p = fisher_exact(table)          # stat = odds ratio
         overall_rows[c] = {**(success / total).to_dict(), "odds ratio": stat, "p": p}
      else:
         p = ffh_exact(table)
         overall_rows[c] = {**(success / total).to_dict(),
                            "Cramer's V": cramers_v(table), "p": p}

      # Step 2: pairwise Fisher's exact (only needed with 3+ types)
      raw_p = []
      for a, b in pair_names:
         ia, ib = types.index(a), types.index(b)
         raw_p.append(fisher_exact([table[ia], table[ib]])[1])
      holm_p = multipletests(raw_p, method="holm")[1]

      for (a, b), ph in zip(pair_names, holm_p):
         pair_rows.setdefault(f"{a} vs {b}", {})[c] = ph

   overall_results = pd.DataFrame(overall_rows).T
   overall_results["p (Holm)"] = multipletests(overall_results["p"], method="holm")[1]
   pair_results = pd.DataFrame(pair_rows).T

   return overall_results, pair_results
   


   


      

       



   

            



