from database.builder import Builder
import clustring
import embedding


class Pipeline:
    def __init__(self, raw_dir):
        self.raw_dir = raw_dir
        self.builder = Builder(raw_dir)
        self.con, self.seed, self.out_dir = self.builder.builder_var()
        # FIX: Embedding must receive out_dir (not raw_dir) and the seed
        self.embedding = embedding.Embedding(self.out_dir, self.con, self.seed)
        self.clustring = clustring.Cluster(self.out_dir, self.con, self.seed)

    def run(self):
        self.builder.build()
        self.embedding.embed()
        # self.clustring.cluster()   # Phase 2 only: reads n_pairs / is_test, needs adapting
