import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt

with rasterio.open("Bengaluru_Landsat_RGB_2025.tif") as src:
    rgb = src.read([1,2,3])

plt.figure(figsize=(8,8))
show(rgb)
plt.show()
