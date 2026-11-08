import os 
import geopandas as gpd
import matplotlib.pyplot as plt 
from pomdp_env import NepalDisasterEnv
import numpy as np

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

print("\n-- DISCRETIZING MAP INTO 5x5 GRID ---")
#Getting the bounding box of Western nepal AOI
minx, miny, maxx, maxy = aoi.total_bounds

#Extracting x and y coordinates from dated landslide points
x_coords = points_dated.geometry.x
y_coords = points_dated.geometry.y

#Compunting a 2d spatial histogram (5x5 grid) to count landslides per zone
counts, xedges, yedges = np.histogram2d(x_coords, y_coords, bins=5, range=[[minx, maxx], [miny, maxy]])

#Flatten 5x5 grid into 25 zones. Normalized into a probablity (1% to 25% daily hazard risk, etc.)
normalized_hazards = (counts.flatten() / counts.max()) * 0.24 + 0.01

print("Calculated Base Hazards for 25 Zones: ")
print(np.round(normalized_hazards, 3))

print("INITIALIZING POMDP ENVIRONMENT")
env = NepalDisasterEnv(grid_size=5, base_hazard=normalized_hazards)
obs, info = env.reset()

print(f"Initial Observation (Day 0): \n{np.round(obs,2)}")

for day in range(1,4):
    action = env.action_space.sample() # Agent picks random zone
    obs, reward, terminated, truncated, info = env.step(action)
    print(f'\nDay {day} | Action Taken (Zone Deployed): {action}')
    print(f'Reward Received: {reward:.2f}')
    print(f"Agent's observation (Note any -1.0 silence signals): \n{np.round(obs,2)}")
