"""No-model baseline: char n-gram TF-IDF nearest-neighbour label copy."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
class NNBaseline:
    def __init__(self, train):
        self.train = train
        self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        X = self.v.fit_transform([r["qn"] for r in train])
        self.nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(X)
    def predict(self, qn):
        _, i = self.nn.kneighbors(self.v.transform([qn])); r = self.train[int(i[0][0])]
        return {"crop": r["crop"], "query_category": r["query_category"], "specific_entity": r["specific_entity"]}
