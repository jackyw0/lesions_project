
import matplotlib.pyplot as plt
import numpy as np

from UHR import types, scans
from main import contrasts, types

#Function: draws a values table as a figure.
#   values: 2D array of values
#   colparam: column labels; 
#   rowparam: row labels
#   totals: if True, adds a "Total" row and column (sums) 
#     if False, shows values rounded to 2 decimals (for sensitivities, fractions)
def table_plot(values, colparam = types, rowparam = contrasts, title = "", totals = False):
  plt.rcParams["figure.dpi"] = 120

  values = np.atleast_2d(np.asarray(values, dtype=float))
  rows, cols = values.shape

  colparam = list(colparam)
  rowparam = list(rowparam)

  if totals:
    table = np.zeros((rows + 1, cols + 1))
    table[0:rows, 0:cols] = values
    table[rows, 0:cols] = values.sum(axis=0)
    table[0:rows, cols] = values.sum(axis=1)
    table[rows, cols] = values.sum()
    colparam = colparam + ["Total"]
    rowparam = rowparam + ["Total"]
    cells = [[f"{int(v)}" for v in row] for row in table]
  else:
    table = values
    cells = [["–" if np.isnan(v) else f"{v:.2f}" for v in row] for row in table]

  n_rows = len(cells)
  height = 0.4 * (n_rows + 1) + 0.6
  width = 2.5 + 1.4 * len(colparam)
  fig, axes = plt.subplots(figsize=(width, height))
  axes.axis("off")


  axes.table(cellText = cells,
             rowLabels = rowparam,
             colLabels = colparam,
             cellLoc = "center",
             bbox = [0, 0, 1, 1])

  fig.suptitle(title)
  plt.tight_layout()
  plt.show()