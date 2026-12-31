"""Differential screen of all Unicode scalar values in cl100k boundary contexts."""
import os, tiktoken, gigatoken, incremental_bpe as b
from itertools import groupby
ref = tiktoken.get_encoding('cl100k_base')
g = gigatoken.Tokenizer.from_tiktoken(os.environ['IBPE_TIKTOKEN_FILE'], pretokenizer='cl100k', special_tokens={})
def check(codes, test, failures):
    text = ''.join(f"{chr(c)}_a {chr(c)}1234 X{chr(c)}ad\n" for c in codes)
    if test(text).tolist() == ref.encode_ordinary(text):
        return
    if len(codes) == 1:
        failures.append(codes[0])
    else:
        check(codes[:len(codes)//2], test, failures)
        check(codes[len(codes)//2:], test, failures)
def run(name, test):
    failures = []
    for base in range(0,0x110000,1024):
        if not 0xd800<=base<=0xdfff:
            check(range(base,base+1024),test,failures)
    print(name, len(failures), flush=True)
    for _, group in groupby(enumerate(failures), lambda pair:pair[1]-pair[0]):
        codes=[c for _,c in group]
        print(hex(codes[0]),hex(codes[-1]),flush=True)
run('giga',lambda t:g.encode(t.encode()))
with b.Engine(backend='blood') as engine:
    run('blood',engine.encode)
