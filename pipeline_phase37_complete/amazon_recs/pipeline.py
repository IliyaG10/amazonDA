"""Legacy Python API. Use an isolated working directory for each Pipeline."""
from .data.builder import Builder


class Pipeline:
    def __init__(self, raw_dir, **options):
        self.raw_dir = raw_dir
        self.builder = Builder(raw_dir, **options)
        self.con, self.seed, self.out_dir = self.builder.builder_var()

    def run(self, embed=True):
        self.builder.build('dataset')
        if embed:
            from .embeddings.catalogue import main as embed_catalogue
            embed_catalogue()
