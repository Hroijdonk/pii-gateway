import os, httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from presidio_analyzer import (AnalyzerEngine, RecognizerRegistry,
                               PatternRecognizer, Pattern)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    EmailRecognizer, IpRecognizer, CreditCardRecognizer,
    IbanRecognizer, UrlRecognizer, PhoneRecognizer, SpacyRecognizer)

GROQ = 'https://api.groq.com/openai/v1/chat/completions'
KEY = os.environ['GROQ_API_KEY']
MODEL = os.environ.get('GROQ_MODEL', 'llama-3.3-70b-versatile')
L = 'cs'

nlp = NlpEngineProvider(nlp_configuration={
    'nlp_engine_name': 'spacy',
    'models': [{'lang_code': L, 'model_name': 'xx_ent_wiki_sm'}],
    'ner_model_configuration': {
        'model_to_presidio_entity_mapping': {
            'PER': 'OSOBA', 'LOC': 'MISTO', 'ORG': 'FIRMA'},
        'labels_to_ignore': ['MISC']},
}).create_engine()

reg = RecognizerRegistry(supported_languages=[L])
for r in (EmailRecognizer, IpRecognizer, CreditCardRecognizer,
          IbanRecognizer, UrlRecognizer):
    reg.add_recognizer(r(supported_language=L))
reg.add_recognizer(PhoneRecognizer(supported_language=L,
                                   supported_regions=('CZ', 'SK')))
reg.add_recognizer(SpacyRecognizer(supported_language=L,
                                   supported_entities=['OSOBA', 'MISTO', 'FIRMA']))
reg.add_recognizer(PatternRecognizer(
    supported_entity='RODNE_CISLO', supported_language=L,
    patterns=[Pattern('rc', r'\b\d{6}/?\d{3,4}\b', 0.6)]))
reg.add_recognizer(PatternRecognizer(
    supported_entity='UCET', supported_language=L,
    patterns=[Pattern('ucet', r'\b(?:\d{1,6}-)?\d{2,10}/\d{4}\b', 0.7)]))

analyzer = AnalyzerEngine(nlp_engine=nlp, registry=reg,
                          supported_languages=[L])
app = FastAPI()

def mask(text, mapping):
    found = sorted(analyzer.analyze(text=text, language=L, score_threshold=0.4),
                   key=lambda x: (x.start, -x.score))
    keep, end = [], -1
    for f in found:                      # odstranění překryvů
        if f.start >= end:
            keep.append(f)
            end = f.end
    for f in reversed(keep):
        orig = text[f.start:f.end]
        tag = mapping.setdefault(orig, f'[{f.entity_type}_{len(mapping)+1}]')
        text = text[:f.start] + tag + text[f.end:]
    return text

@app.post('/v1/chat/completions')
async def chat(req: Request):
    body = await req.json()
    body['stream'] = False
    mapping = {}
    for m in body['messages']:           # maskuje i historii asistenta
        if isinstance(m.get('content'), str):
            m['content'] = mask(m['content'], mapping)
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(GROQ, json=body,
                         headers={'Authorization': f'Bearer {KEY}'})
    data = r.json()
    for ch in data.get('choices', []):
        if isinstance(ch.get('message', {}).get('content'), str):
            for orig, tag in mapping.items():
                ch['message']['content'] = ch['message']['content'].replace(tag, orig)
    return JSONResponse(data, status_code=r.status_code)

@app.get('/v1/models')
async def models():
    return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model'}]}
