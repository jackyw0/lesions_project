import matplotlib.pyplot as plt
import numpy as np

from UHR import true_types, scans
from main import contrasts, true_types

#Function: draws a values table as a figure.
#   values: 2D array or DataFrame of values (numbers or text, e.g. "9 (52.9%)")
#   colparam: column labels
#   rowparam: row labels
#   totals: if True, adds a "Total" row and column (sums) - numbers only
#   decimals: decimal places for numeric cells; text cells are shown as-is
#   fontsize: text size in the table (title is 2 larger); the figure grows to fit
#   save: file name (e.g. "table.png") to save a 300 dpi copy for posters/papers; None = don't save
def table_plot(values, colparam = true_types, rowparam = contrasts, title = "", totals = False,
               decimals = 2, fontsize = 14, save = None):
  plt.rcParams["figure.dpi"] = 120

  values = np.atleast_2d(np.asarray(values, dtype=object))
  rows, cols = values.shape

  colparam = list(colparam)
  rowparam = list(rowparam)

  # format one cell: numbers get rounded, text passes through, NaN shows as "–"
  def fmt(v, d):
    if isinstance(v, str):
      return v
    if v is None or np.isnan(float(v)):
      return "–"
    return f"{float(v):.{d}f}"

  if totals:
    nums = values.astype(float)
    table = np.zeros((rows + 1, cols + 1))
    table[0:rows, 0:cols] = nums
    table[rows, 0:cols] = nums.sum(axis=0)
    table[0:rows, cols] = nums.sum(axis=1)
    table[rows, cols] = nums.sum()
    colparam = colparam + ["Total"]
    rowparam = rowparam + ["Total"]
    cells = [[fmt(v, 0) for v in row] for row in table]
  else:
    cells = [[fmt(v, decimals) for v in row] for row in values]

  # figure size scales with the font and with the longest text in each part
  scale = fontsize / 10
  longest_row = max(len(str(r)) for r in rowparam)
  longest_col = max([len(str(c)) for c in colparam] + [len(c) for row in cells for c in row])
  n_rows = len(cells)
  height = (0.4 * (n_rows + 1) + 0.6) * scale
  width = (0.09 * longest_row + 0.09 * longest_col * len(colparam) + 0.6) * scale
  fig, axes = plt.subplots(figsize=(width, height))
  axes.axis("off")

  tbl = axes.table(cellText = cells,
                   rowLabels = rowparam,
                   colLabels = colparam,
                   cellLoc = "center",
                   bbox = [0, 0, 1, 1])
  tbl.auto_set_font_size(False)           # stop matplotlib from shrinking the text
  tbl.set_fontsize(fontsize)
  for (r, c), cell in tbl.get_celld().items():
    if r == 0 or c == -1:                 # header row and row labels in bold
      cell.set_text_props(weight = "bold")

  fig.suptitle(title, fontsize = fontsize + 2)
  plt.tight_layout()
  if save:
    plt.savefig(save, dpi = 300, bbox_inches = "tight")
  plt.show()