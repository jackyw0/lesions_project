
import matplotlib.pyplot as plt
import numpy as np

from desc_stats import types, locations

from main import contrasts, true_types

def table_plot(table_values, colparam = locations, rowparam = types, title="Lesion type by brain"):
  plt.rcParams["figure.dpi"] = 200
  rows, cols = table_values.shape

  colparam = np.append(colparam, "Total")
  rowparam = np.append(rowparam, "Total")

  table = np.zeros((rows + 1, cols + 1), dtype=int)
  table[0:rows, 0:cols] = table_values
  table[rows, 0:cols] = table_values.sum(axis=0)
  table[0:rows, cols] = table_values.sum(axis=1)
  table[rows,cols] = table_values.sum()

  height = 0.4 * (rows + 2) + 0.6  
  fig, axes = plt.subplots(figsize=(7, height))
  axes.axis("off")

  t = axes.table(cellText = table,
                 rowLabels = rowparam,
                 colLabels = colparam,
                 loc="center",
                 cellLoc = "center")

  t.scale(1, 1.6)
  
  axes.set_title(title)
  plt.tight_layout()
  plt.show()


def analysis_plot(values, colparam = true_types, rowparam = contrasts, title = "Sensitivity"):
  fig, axes = plt.subplots(figsize=(10, 2.5))
  axes.axis("off")

  values = np.round(values, 2)
  t = axes.table(cellText = values,
                  rowLabels = rowparam,
                  colLabels = colparam,
                  loc="center",
                  cellLoc = "center")

  t.scale(1, 1.6)

  axes.set_title(title)

  plt.tight_layout()
  plt.show()