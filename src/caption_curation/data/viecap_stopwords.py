"""The stop words of the ViECap release's training filter (``load_annotations.py::load_stopwords``).

An entity that is in this set is not put into the hard prompt of a training caption. The set is
the release's list of English stop words, its list of punctuation marks (a space included) and
its seven extra words for pictures; it is copied as data, lower case, and a test compares it with
the release's function.
"""

from __future__ import annotations

PUNCTUATION = tuple("!\"#$%&'()*+, -./:;<=>?@[\\]^_`{|}~")
PICTURE_WORDS = ("photo", "image", "picture", "pic", "side", "part", "background")
# The English stop words, separated by blanks (none of them contains one); the typographic
# apostrophes of some contractions are written as escapes.
ENGLISH_STOP_WORDS = """
'd 'll 'm 're 's 've a about after afterwards again against ain all almost alone along already
also although always am among amongst amoungst amount an and another any anyhow anyone anything
anyway anywhere are aren aren't as at back be became because become becomes becoming been before
beforehand being below beside besides between beyond bill both bottom but by ca call can cannot
cant co con could couldn couldn't couldnt cry d de describe detail did didn didn't do does doesn
doesn't doing don don't done down due during each eg eight either eleven else elsewhere empty
enough etc even ever every everyone everything everywhere except few fifteen fifty fill find
fire first five for former formerly forty found four from front full further get give go had
hadn hadn't has hasn hasn't hasnt have haven haven't having he hence her here hereafter hereby
herein hereupon hers herself him himself his how however hundred i ie if in inc indeed interest
into is isn isn't it it's its itself just keep kg km last latter latterly least less ll ltd m ma
made make many may me meanwhile might mightn mightn't mill mine more moreover most mostly move
much must mustn mustn't my myself n't name namely needn needn't neither never nevertheless next
nine no nobody none noone nor not nothing now nowhere n\u2018t n\u2019t o of off often on once
one only onto or other others otherwise our ours ourselves out over own per perhaps please put
quite rather re really regarding s same say see seem seemed seeming seems serious several shan
shan't she she's should should've shouldn shouldn't show since sincere six sixty so some somehow
someone something sometime sometimes somewhere still such system t take ten than that that'll
the their theirs them themselves then thence there thereafter thereby therefore therein
thereupon these they thick thin third this those though three through throughout thru thus to
together too top toward towards twelve twenty two un unless until up upon us used using various
ve very via was wasn wasn't we well were weren weren't what whatever when whence whenever where
whereafter whereas whereby wherein whereupon wherever whether which while whither who whoever
whole whom whose why will with within without won won't would wouldn wouldn't y yet you you'd
you'll you're you've your yours yourself yourselves \u2018d \u2018ll \u2018m \u2018re \u2018s
\u2018ve \u2019d \u2019ll \u2019m \u2019re \u2019s \u2019ve
""".split()  # noqa: SIM905  (a long word list reads better as text)

STOPWORDS = frozenset((*ENGLISH_STOP_WORDS, *PUNCTUATION, *PICTURE_WORDS))
