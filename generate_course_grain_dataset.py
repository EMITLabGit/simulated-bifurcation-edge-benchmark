import maxcut
import os


nodes = [100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
density = [50]
seed = [6000, 6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, 6009]


# nodes = [100, 500]
# density = [10, 50]
# seed = [6000, 6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, 6009]

out_dir = os.path.join(maxcut.MAXCUT_DATASET_DIR, "Course_Grain")

maxcut.dataset_gen (nodes, density, seed, out_dir)

