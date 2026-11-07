import os 
import geopandas as gpd
import matplotlib.pyplot as plt 

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# Path to our zenodo data. 
base_path = "LandslideInventory_FarWesternNepal/"

# Defining our area of interest (aoi). For reference, .shp files are shapefiles
# are a digital vector data storage to map and analyze geographic features. 
aoi = gpd.read_file(base_path+ "LandslideInventory_FarWesternNepal_AOI.shp")
points_dated = gpd.read_file(base_path+ "LandslideInventory_FarWesternNepal_Points_Dated1992_2018.shp")
all_points = gpd.read_file(base_path + "LandslideInventory_FarWesternNepal_Points.shp")

#Inspecting columns, coordinate system (CRS), and the first few rows.
print("CRS: ", points_dated.crs)
print("Total Points: ", len(all_points))
print("Dated Points: ", len(points_dated))
print("\nColumns in Dated Points: ", points_dated.columns.tolist())
print(points_dated.head())

# Feature filtering/exactraction
high_slope_threshold = 30.0 # 30 degrees slope threshold
if 'Slope' in points_dated.columns and 'Elevation' in points_dated.columns:
    high_risk_landslides = points_dated[points_dated['Slope'] > high_slope_threshold]
    print(f"\n--- POMDP STATE PREPARATION ---" )
    print(f"High-slope hazard zones (> {high_slope_threshold} degrees): {len(high_risk_landslides)} locations")

    landslides_by_year = points_dated['Year'].value_counts().sort_index()
    print("\nLandslide frequency by year (sample): ")
    print(landslides_by_year.tail(5))


# PLt to verify spatial distribution

fig, ax = plt.subplots(figsize=(8, 8))
aoi.plot(ax=ax, color='lightgrey', edgecolor='black')
points_dated.plot(ax=ax, markersize=2, color='red', alpha=0.5)
plt.title("Far Western Nepal Landslide Inventory (1992-2018)")


# Currently saves map to output folder.
output_map_path = os.path.join(output_dir, "nepal_landslide_inventory_map.png")
plt.savefig(output_map_path, dpi = 300, bbox_inches = 'tight')
print(f"Map successfully saved to: {output_map_path}")
plt.close()

