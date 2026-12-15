from database.builder import Builder
from split import Splitter
from labels import LabelBuilder
import os
os.chdir("/media/ghaedi/Data/amazonDA")
RAW_DIR = "/media/ghaedi/Data/amazon"   # same raw_dir you gave Builder before

b = Builder(RAW_DIR)
con, seed, out_dir = b.builder_var()

# 1) rebuild only the hub-filtered pairs (cross-category only)
b.feature_builder.filter_pairs()

# 2) item table: merged categories, popularity buckets, held-out items
sp = Splitter(con, out_dir, seed=seed)
sp.build_items()
sp.time_proof()

# 3) weak labels + evaluation ground truth + proof table
LabelBuilder(con, out_dir, seed=seed).build()
