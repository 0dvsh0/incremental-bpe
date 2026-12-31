"""Exercise sparse restart guards, rejected ABI calls and pure-cache reuse."""
import os,random,tiktoken
from array import array
import incremental_bpe as b
from incremental_bpe import _native

if not __debug__:
    raise SystemExit("Assertions required")
ref=tiktoken.get_encoding("cl100k_base")
part="A 're we'll hello 12_3A 4--\t\r\n\u0301éa ?!"*18
with b.Engine(bulk_vocab=os.environ["IBPE_TIKTOKEN_FILE"]) as engine:
    data=part.encode()
    with engine.open("abc") as doc:
        raw=doc._bulk(data[1:])
        unchanged=doc.snapshot_with_revision()
        for cut,bulk,status in [(1,raw,b.NEED_SPACE),(2,raw,b.INTERNAL),
                                (1,raw[:-1],b.INTERNAL),(len(data)+1,raw,b.INTERNAL)]:
            meta=array("Q",[0])*4
            result=_native.edit_bulk(doc._handle,0,0,data,cut,bulk,array("I"),meta)
            assert result==status,(cut,result,status)
            assert doc.snapshot_with_revision()==unchanged
            if status==b.NEED_SPACE:
                assert meta[2]>0
        doc.edit(0,0,data)
        assert doc.snapshot().tolist()==ref.encode_ordinary("abc"+part)
    with engine.open("can't") as doc:
        ids=doc.snapshot()
        prev="can't"
        for i in range(len(part)+1):
            for rev,remove,append in [(2*i,len(prev[5:].encode()),part),
                                      (2*i+1,len(part[i:].encode()),"ed")]:
                before=prev.encode()
                prev=(before[:len(before)-remove]+append.encode()).decode()
                r,k,tail=doc.edit(rev,remove,append)
                assert r==rev+1
                ids=ids[:k]+tail
                assert ids.tolist()==ref.encode_ordinary(prev) and ids==doc.snapshot(),(i,rev)
        print("bulk capacity, invalid cut, bad token length, and",len(part)+1,"rollback positions passed")
with b.Engine(backend="blood") as engine, engine.open() as doc:
    rng=random.Random(2674)
    prev=""
    for i in range(500):
        text=" ".join("".join(rng.choices("XYZabcdefGH",k=19)) for j in range(100))
        if i%10==9:
            text+=" tail "*10+"x"*129
        if i%100==99:
            doc.compact()
        doc.edit(i,len(prev),text)
        assert doc.snapshot().tolist()==ref.encode_ordinary(text)
        prev=text
    print("500 large pure Blood replacements and cache rotations matched")
