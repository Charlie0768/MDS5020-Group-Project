"""Research-only fitted lexical model for the Week11 candidate."""
import numpy as np
from scipy import sparse
from features import make_features,NBWeight,lm_features
from experiment import classifier

class LexicalModel:
    def __init__(self,style,config):self.style=style;self.config=config
    def fit(self,texts,y):
        self.features=make_features('base' if self.style=='pure_nb' else self.style)
        X=self.features.fit_transform(texts,y);self.weight=None
        if self.style!='pure_nb':
            self.weight=NBWeight(alpha=self.config['alpha']).fit(X,y);X=self.weight.transform(X)
        if 'lm' in self.style:X=sparse.hstack([X,lm_features(texts)],format='csr')
        self.classifier=classifier(self.config,self.style=='pure_nb');self.classifier.fit(X,y)
        self.classes_=self.classifier.classes_
        return self
    def predict_proba(self,texts):
        X=self.features.transform(texts)
        if self.weight is not None:X=self.weight.transform(X)
        if 'lm' in self.style:X=sparse.hstack([X,lm_features(texts)],format='csr')
        return self.classifier.predict_proba(X)

def positive(model,X):return model.predict_proba(X)[:,list(model.classes_).index(1)]

def predict_probabilities(payload,texts,vectors):
    if payload['selection']['style']=='original_R5_blend':
        selection=payload['original']['selection'];w=selection['semantic_weight']
        return (1-w)*positive(payload['original']['lexical'],texts)+w*positive(payload['original']['semantic'],vectors)
    p=positive(payload['lexical'],texts)
    if payload['selection']['style'].endswith('_blend'):
        w=payload['selection']['semantic_weight'];p=(1-w)*p+w*positive(payload['semantic'],vectors)
    return p
