import os
if os.path.isdir("/media/ghaedi/Data/amazonDA"):
    os.chdir("/media/ghaedi/Data/amazonDA")      # the folder that contains parquet/

import duckdb
from embedding import Embedding

con = duckdb.connect()
Embedding("parquet", con, seed=42).embed_dataset_items()