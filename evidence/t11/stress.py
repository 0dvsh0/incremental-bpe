"""Run against the installed Linux wheel."""
import os,random,tiktoken
import incremental_bpe as ib
from concurrent.futures import ThreadPoolExecutor
from array import array
from threading import Barrier

if not __debug__:
    raise SystemExit("enable assertions")
ref=tiktoken.get_encoding('cl100k_base')
def check(session,ids,text,i,keep,part):
    new=text[:keep]+part
    rev,n,tail=session.edit(i,len(text[keep:].encode()),part.encode() if i%2 else part)
    assert 0<=n<=len(ids) and rev==i+1
    ids=ids[:n]+tail
    assert ids==session.snapshot() and ids.tolist()==ref.encode_ordinary(new), i
    return ids,new

def worker(k):
    rng=random.Random(80191+k)
    text="hello"
    with engine.open(text) as s:
        ids=s.snapshot()
        for i in range(250):
            if i%17==0: s.compact()
            stop=rng.randrange(len(text)+1)
            atoms=["if key: ", "return 0", "x", " y","  ", "\r\n", "\x00", "123", "x_", "'s", "é", "\U0001f680", "∇", "‘", "中", "१", "'ſ", "K"]
            part="".join(rng.choices(atoms,k=rng.randrange(250,650)))
            ids,text=check(s,ids,text,i,stop,part)
    return 250

with ib.Engine(bulk_vocab=os.environ["IBPE_TIKTOKEN_FILE"]) as engine:
    with ThreadPoolExecutor(8) as pool:
        print("8 sessions",sum(pool.map(worker,range(8))),"grouped edits, all IDs equal",flush=True)
        with engine.open("initial") as s:
            barrier=Barrier(8)
            def race(i):
                data="number "+str(i)+" marker\n"*400
                barrier.wait()
                try:
                    s.edit(0,0,data)
                    return data
                except ib.IbpeError as exc:
                    assert exc.status==ib.STALE_REVISION
                    return None
            winner,=[r for r in pool.map(race,range(8)) if r is not None]
            assert s.revision==1 and s.snapshot().tolist()==ref.encode_ordinary("initial"+winner)
            print("8 writers one revision, 1 commit, 7 stale, IDs equal",flush=True)
    with engine.open("init",isolated=True) as s:
        check(s,s.snapshot(),"init",0,3,"ab wx "*256)
    with engine.open() as s:
        text=""
        ids=array("I")
        n=0
        for base in range(0,0x110000,1024):
            if 0xd800<=base<0xe000:continue
            data="start "+''.join(f"{chr(c)}_a {chr(c)}1234 X{chr(c)}ad\n" for c in range(base,base+1024))
            ids,text=check(s,ids,text,n,0,data)
            n+=1
        print(n*1024,"Unicode scalar values in fixed boundary contexts, hybrid IDs equal",flush=True)
    with engine.open() as s:
        ids,text=array("I"),""
        for i in range(2000):
            rng=random.Random(i+14812)
            def scalar():
                x=rng.randrange(0x110000)
                return chr(x) if not 0xd800<=x<0xe000 else 'Q'
            data="head "+''.join(rng.choices([scalar() for _ in range(40)]+["a","'re","'s","1","a_"," x ","\t"],k=300))
            ids,text=check(s,ids,text,i,0,data)
        print("2000 seeded Unicode edits, hybrid IDs equal",flush=True)
