"""Which captions get a FLUX render (stage 03).

``pilot``      the uniform sample that is rendered and labelled first, and the label:
               cosine(caption, render) - cosine(caption, SD picture)
``features``   the 101 render-free features of every caption (``columns``: one function per group;
               ``typicality``: the k-means and PCA part of them; the selector uses no word list:
               its text statistics are lengths, the source's own word frequencies and duplicates)
``regressor``  the ridge regressor that predicts the gain from the features
``score``      the rank-sum score and the learned order
``priority``   the priority render set of the arms that read the ranking (the pilot, a poorly
               matched group of poorly served captions, the long captions, each in the learned
               order)

Everything takes explicit arrays or paths and returns arrays; the stage glue (run directories,
logs, figures) lives in ``stages``. Import the submodule you need (``from ..selection.score import
ranking``): this package imports nothing, so loading one module does not load scikit-learn.
"""
