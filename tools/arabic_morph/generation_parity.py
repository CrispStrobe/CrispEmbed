#!/usr/bin/env python3
"""Compare the native generator against CAMeL Tools on the pinned A-tier DB."""
import argparse
from collections import Counter
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import types

TEXT_SHA = "2dfbec413288e7da96723d7926c0e74f2e90ef6994c6f7e995a27a8df079ecff"
BIN_SHA = "fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909"
PROFILE = set("diac lex root pos prc3 prc2 prc1 prc1.5 prc0 per asp vox mod form_gen gen "
              "form_num num stt cas enc0 enc1 enc2 rat source".split())

def cases():
    for lemma in ["كَتَب","قَال","بَاع","وَعَد","رَمَى","سَأَل","مَدّ","دَحْرَج","ٱِسْتَغْفَر","آمَن","أَكَل","وَفَى"]:
        for f in [{"pos":"verb"}, {"pos":"verb","asp":"p","vox":"a","per":"3","num":"s","gen":"m"},
                  {"pos":"verb","asp":"i","vox":"a","mod":"i"}, {"pos":"verb","asp":"c","vox":"a"}]:
            yield lemma, f
    for lemma in ["كِتَاب","رَجُل","مَدْرَسَة","يَوْم","قَلَم","طَالِب"]:
        for f in [{"pos":"noun"}, {"pos":"noun","num":"p","cas":"n"},
                  {"pos":"noun","stt":"d","cas":"g","prc0":"Al_det"}]:
            yield lemma, f
    yield "زززززز", {"pos":"verb"}

def verified(path, sha):
    with open(path,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=sha:
            raise ValueError(f"unverified input: {path}")

def compare(lib, db, digest, reference, profile=None):
    err=C.create_string_buffer(1024)
    h=lib.crispembed_ar_morph_open_db(str(db).encode(),digest.encode(),0,err,len(err))
    if not h:
        raise RuntimeError(err.value.decode())
    total=matched=nonempty=nresults=0
    try:
        for lemma, f in cases():
            b=lemma.encode()
            feat=json.dumps(f).encode()
            buf=C.c_void_p()
            n=C.c_size_t()
            rc=lib.crispembed_ar_morph_generate(h,b,len(b),feat,len(feat),C.byref(buf),C.byref(n),err,len(err))
            if rc:
                raise RuntimeError((lemma,f,rc,err.value.decode()))
            try:
                native=json.loads(C.string_at(buf,n.value))
            finally:
                lib.crispembed_ar_morph_string_free(buf)
            python=reference.generate(lemma,f)
            total+=1
            nonempty+=bool(python)
            nresults+=len(python)
            if profile:
                python=[{k:v for k,v in x.items() if k in profile} for x in python]
            def counted(a):
                return Counter(json.dumps(x,sort_keys=True,ensure_ascii=False) for x in a)
            if counted(native)==counted(python):
                matched+=1
            else:
                print("difference",lemma,f,len(native),len(python),file=sys.stderr)
        return {"queries":total,"matching":matched,"nonempty":nonempty,"reference_analyses":nresults}
    finally:
        lib.crispembed_ar_morph_free(h)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-library",required=True)
    parser.add_argument("--text-db",required=True,type=Path)
    parser.add_argument("--binary-db",required=True,type=Path)
    parser.add_argument("--reference-checkout",type=Path,help="Local CAMeL Tools 1.6-compatible MIT source")
    args=parser.parse_args()
    verified(args.text_db,TEXT_SHA)
    verified(args.binary_db,BIN_SHA)
    if args.reference_checkout:
        sys.path.insert(0,str(args.reference_checkout))
    # No builtin databases or network catalogue. The reference loader receives
    # only the explicitly verified CC BY data above. Its generator is unchanged.
    catalogue=types.ModuleType("camel_tools.data")
    catalogue.CATALOGUE=None
    sys.modules["camel_tools.data"]=catalogue
    from camel_tools.morphology.database import MorphologyDB
    from camel_tools.morphology.generator import Generator
    reference=Generator(MorphologyDB(str(args.text_db),"g"))
    lib=C.CDLL(args.native_library)
    p=C.c_void_p
    lib.crispembed_ar_morph_open_db.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_char_p,C.c_size_t]
    lib.crispembed_ar_morph_open_db.restype=p
    lib.crispembed_ar_morph_free.argtypes=[p]
    lib.crispembed_ar_morph_generate.argtypes=[p,C.c_char_p,C.c_size_t,C.c_char_p,C.c_size_t,
                                               C.POINTER(p),C.POINTER(C.c_size_t),C.c_char_p,C.c_size_t]
    lib.crispembed_ar_morph_string_free.argtypes=[p]
    text=compare(lib,args.text_db,TEXT_SHA,reference)
    binary=compare(lib,args.binary_db,BIN_SHA,reference,PROFILE)
    print(json.dumps({"text":text,"binary":binary},indent=2))
    return int(any(x["queries"]!=x["matching"] or x["nonempty"]==0 for x in (text,binary)))

if __name__=="__main__":
    sys.exit(main())
