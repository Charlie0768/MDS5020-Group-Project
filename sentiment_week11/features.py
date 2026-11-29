"""Week11 word-processing ablations; all supervised weights remain fold-local."""
import csv
import re
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import FeatureUnion

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'sentiment_round2'))
from r2_models import finance_tokens, NBWeight, FinancialSignals
from sentiment_features import normalize_text
import nltk
nltk.data.path.insert(0,str(ROOT/'assets/nltk_data'))
CATEGORIES=['Negative','Positive','Uncertainty','Litigious','Strong_Modal','Weak_Modal','Constraining']
PROTECTED={'not','no','nor','never','without','neither','nothing','none','only','but','however','although','despite',
           'very','more','less','too','against','up','down','over','under','above','below','out','off'}

@lru_cache(maxsize=50000)
def processed(text,lemma=False,stop=False):
    tokens=finance_tokens(text)
    if lemma:
        from nltk.stem import WordNetLemmatizer
        words=[t for t in tokens if re.fullmatch("[a-z]+(?:'[a-z]+)?",t)]
        tagged=iter(nltk.pos_tag(words,lang='eng'))
        lemmatizer=WordNetLemmatizer();result=[]
        for token in tokens:
            if re.fullmatch("[a-z]+(?:'[a-z]+)?",token):
                original,tag=next(tagged)
                result.append(lemmatizer.lemmatize(original,{'J':'a','V':'v','N':'n','R':'r'}.get(tag[0],'n')))
            else:result.append(token)
        tokens=result
    if stop:
        words=set(nltk.corpus.stopwords.words('english'))-PROTECTED
        tokens=[t for t in tokens if t not in words]
    return tuple(tokens)

class WordTokenizer:
    def __init__(self,style):self.style=style
    def __call__(self,text):
        return list(processed(text,lemma='lemma' in self.style,stop='stop' in self.style))

def make_features(style):
    return FeatureUnion([
        ('char',CountVectorizer(preprocessor=normalize_text,lowercase=False,analyzer='char',ngram_range=(2,5),
                               min_df=2,max_features=120000,binary=True,dtype=np.float64)),
        ('word',CountVectorizer(tokenizer=WordTokenizer(style),token_pattern=None,lowercase=False,
                               ngram_range=(1,2),min_df=2,max_features=50000,binary=True,dtype=np.float64))])

@lru_cache(maxsize=1)
def lexicon():
    with (ROOT/'assets/LM_1993_2025.csv').open(encoding='utf-8-sig',newline='') as f:
        return {r['Word'].lower():np.asarray([float(r[c])>0 for c in CATEGORIES],dtype=float) for r in csv.DictReader(f)}

def lm_features(texts):
    lookup=lexicon();result=[]
    for text in texts:
        tokens=list(processed(text));words=[t for t in tokens if re.fullmatch('[a-z]+',t)]
        counts=np.zeros(7);negated=np.zeros(2);remaining=0
        for token in tokens:
            if token in {'.',',',';',':','!','?','but','however','although','但','但是','然而'}:remaining=0
            score=lookup.get(token,np.zeros(7));counts+=score
            if remaining:negated+=score[:2];remaining-=1
            if token in {'not','no','never','without','neither','nor'}:remaining=3
        result.append(np.r_[np.log1p(counts),counts/max(len(words),1),negated,
                            counts[1]-counts[0],float(bool(words))])
    return sparse.hstack([sparse.csr_matrix(result),FinancialSignals().transform(texts)],format='csr')
