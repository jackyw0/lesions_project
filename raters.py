import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

file_3t = pd.read_csv("csv_files/eval20261019_2-Table 1.csv")
file_7t = pd.read_csv("csv_files/UHR_Final-Table 1.csv")
file_3t_164evens = file_3t[(file_3t["brainID"] == 164) & (file_3t["lesionID"] % 2 == 0)]

contrasts = ["MPRAGE", "FLR", "T2"]
true_types = ["subcortical", "juxtacortical", "leukocortical", "intracortical", "subpial"]


#Function: inter-rater agreement on the lesions rated by all raters
#   For each lesion on each contrast, counts how many raters gave the most common
#   classification (e.g. 3 = three of the four raters gave the same answer)
#   by = "contrast" -> one row per contrast
#   by = "type"     -> one row per 7T lesion type (pooled over the 3 contrasts;
#                      n = lesion ratings, i.e. lesions x 3 contrasts)
#  Output: table - rows = contrast or type, labeled with n, e.g. "MPRAGE (n=17)";
#                  columns = number (and % of n) of lesions where 1, 2, 3, or 4 raters agreed,
#                  and ">=3 agree"; cells are text, e.g. "9 (52.9%)"
def rater_analysis(by = "contrast", file = file_3t_164evens, types = true_types):
   # 7T type for each lesion
   ref = file_7t.rename(columns={"Brain": "brainID", "lesion number": "lesionID"})
   ref["true"] = ref.iloc[:, 6].astype(str).str.strip().str.lower()
   ref = ref[["brainID", "lesionID", "true"]]

   # 1. For each lesion on each contrast, how many raters gave the most common answer
   rows = []
   for c in contrasts:
      sub = file[file["contrast"] == c].copy()
      sub["classification"] = (sub["classification"].astype(str).str.strip().str.lower()
                               .replace("nan", np.nan))

      # rows = lesions, columns = raters
      wide = sub.pivot_table(index=["brainID", "lesionID"], columns="user",
                             values="classification", aggfunc="first")
      n_raters = wide.shape[1]

      for (brain, lesion), ratings in wide.iterrows():
         if ratings.notna().sum() == 0:
            continue
         rows.append({"brainID": brain, "lesionID": lesion, "contrast": c,
                      "top": ratings.value_counts().max()})

   agree = pd.DataFrame(rows).merge(ref, on=["brainID", "lesionID"], how="left")

   # 2. Count lesions by agreement level, per contrast or per type
   group = "contrast" if by == "contrast" else "true"
   order = contrasts if by == "contrast" else [t for t in types if t in agree["true"].unique()]

   counts = (pd.crosstab(agree[group], agree["top"])
               .reindex(index=order, columns=range(1, n_raters + 1), fill_value=0))
   counts.columns = [f"{k} agree" for k in counts.columns]
   counts.loc["All"] = counts.sum()
   counts[">=3 agree"] = counts[[f"{k} agree" for k in range(3, n_raters + 1)]].sum(axis=1)

   # 3. Add the proportion next to each count, e.g. "9 (52.9%)"
   n = counts[[f"{k} agree" for k in range(1, n_raters + 1)]].sum(axis=1)
   pct = counts.div(n, axis=0) * 100
   table = counts.astype(int).astype(str) + " (" + pct.round(1).astype(str) + "%)"

   # 4. Put n in the row labels
   table = table.rename(index=lambda r: f"{r} (n={n[r]})")
   table.index.name = None
   return table






#Function: what the raters agreed on, for each contrast (stacked bar)
#   Each lesion on each contrast falls into one group, based on the most common answer:
#     ">=3 agree: lesion type" - at least 3 raters gave the same lesion type
#     ">=3 agree: not visible" - at least 3 raters said not visible / undetermined
#     "2 agree"                - the most common answer was given by only 2 raters
#     "no agreement"           - all raters gave different answers
#  Output: horizontal 100% stacked bar, one bar per contrast plus "All"
def rater_plot(file = file_3t_164evens, title = "What raters agreed on", fontsize = 14):
   groups = [">=3 agree: lesion type", ">=3 agree: not visible", "2 agree", "no agreement"]
   colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]

   # 1. Group each lesion rating
   rows = []
   for c in contrasts:
      sub = file[file["contrast"] == c].copy()
      sub["classification"] = sub["classification"].astype(str).str.strip().str.lower()
      wide = sub.pivot_table(index="lesionID", columns="user",
                             values="classification", aggfunc="first")
      for _, ratings in wide.iterrows():
         counts = ratings.value_counts()
         top, answer = counts.iloc[0], counts.index[0]
         if top >= 3:
            g = groups[1] if answer in ("not_visible", "undetermined") else groups[0]
         elif top == 2:
            g = groups[2]
         else:
            g = groups[3]
         rows.append({"contrast": c, "group": g})

   d = pd.DataFrame(rows)
   table = pd.crosstab(d["contrast"], d["group"]).reindex(index=contrasts, columns=groups, fill_value=0)
   table.loc["All"] = table.sum()
   table = table.iloc[::-1]                    # so the first contrast is drawn at the top
   n = table.sum(axis=1)
   share = table.div(n, axis=0)

   # 2. Draw
   fig, ax = plt.subplots(figsize=(10, 0.7 * len(table) + 1.8))
   left = np.zeros(len(table))
   for g, col in zip(groups, colors):
      ax.barh(range(len(table)), share[g], left=left, color=col, height=0.6,
              edgecolor="white", linewidth=2, label=g)
      for i, (s, k) in enumerate(zip(share[g], table[g])):
         if k > 0 and s >= 0.06:               # label segments wide enough to fit the number
            ax.text(left[i] + s / 2, i, str(k), ha="center", va="center",
                    fontsize=fontsize - 2, color="#191919")
      left += share[g].values

   ax.set_yticks(range(len(table)))
   ax.set_yticklabels([f"{r} (n={n[r]})" for r in table.index], fontsize=fontsize)
   ax.set_xlim(0, 1)
   ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
   ax.tick_params(axis="x", labelsize=fontsize - 2, colors="#666666")
   for side in ["top", "right", "left"]:
      ax.spines[side].set_visible(False)
   ax.spines["bottom"].set_color("#cccccc")
   ax.tick_params(axis="y", length=0)
   ax.set_xlabel("Share of lesions", fontsize=fontsize - 2, color="#666666")
   ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False,
             fontsize=fontsize - 2)
   fig.suptitle(title, fontsize=fontsize + 2)
   plt.tight_layout()
   plt.show()


