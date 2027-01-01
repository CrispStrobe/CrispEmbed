"""Generate compact Dart inflection tables with Python 3.10+ (standard library).

Run python3 tool/words.py [directory-containing-the-two-pinned-inputs].
Only raw dictionary and ending data are used. No upstream code or glosses
are embedded. The generator and Dart implementation use this package's MIT
license. Source data attribution and permission from the pinned README.md
at https://github.com/mk270/whitakers-words

Copyright William A. Whitaker (1936-2010)

This is a free program, which means it is proper to copy it and pass
it on to your friends. Consider it a developmental item for which
there is no charge. However, just for form, it is Copyrighted
(c). Permission is hereby freely given for any and all use of program
and data. You can sell it as your own, but at least tell me.

This version is distributed without obligation, but the developer
would appreciate comments and suggestions.

All parts of the WORDS system, source code and data files, are made freely
available to anyone who wishes to use them, for whatever purpose.
"""
import hashlib
import re
import sys
import urllib.request
from collections import defaultdict
from functools import cache
from pathlib import Path

REV = 'e958a5bbc17327884dacfcfe8ec5df789a30eaa4'
BASE = f'https://raw.githubusercontent.com/mk270/whitakers-words/{REV}/'
SHA = {
    'DICTLINE.GEN': '8f6c0fc84d12859abc863eac84ddd49b7e039503855ca34c1d44a6e78abf7569',
    'INFLECTS.LAT': 'dd0f019669719d820f690a6199286f6f54addfb06e959a7592699f8c7e6d2a9b',
}
OUT = Path(__file__).resolve().parents[1] / 'lib/src'


def lines(name):
    if len(sys.argv) > 1 and sys.argv[1] != '--personal-objects':
        data = (Path(sys.argv[1]) / name).read_bytes()
    else:
        with urllib.request.urlopen(BASE + name, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA[name]:
        raise ValueError(f'Unexpected checksum for {name}')
    return data.decode('latin1').splitlines()


POS = dict(N='noun', ADJ='adj', V='verb', PRON='pron', PACK='pron',
           NUM='num', PREP='prep', ADV='adv', CONJ='conj', INTERJ='intj')
TENSE = dict(PRES='Pres', PERF='Perf', IMPF='Imp', PLUP='Pqp', FUT='Fut', FUTP='FutPerf')
DEGREE = dict(POS='Pos', COMP='Cmp', SUPER='Sup')
NUMBER = dict(S='Sing', P='Plur')
GENDER = dict(M='Masc', F='Fem', N='Neut', C='Com')
LONG = str.maketrans('aeiou', 'āēīōū')
SHORT = str.maketrans('āēīōū', 'aeiou')


def features(**pairs):
    return '|'.join(f'{key}={value}' for key, value in sorted(pairs.items()) if value)


def nominal_length(ending, case, number, decl):
    # Mark predictable ending quantities only. A missing mark is unknown.
    if number == 'P':
        if ending == 'i' and case in ('NOM','VOC'):
            return 'ī'
        for tail in ('arum', 'orum', 'erum', 'as', 'os', 'es', 'us', 'is'):
            if ending.endswith(tail) and (tail != 'us' or decl == '4'):
                if not ending.endswith('ibus'):
                    return ending[:-len(tail)] + tail[0].translate(LONG) + tail[1:]
    if number == 'S' and case in ('DAT', 'ABL', 'GEN', 'LOC'):
        if ending.endswith(('o', 'i', 'u')) and not ending.endswith(('ai', 'ui', 'ei')):
            return ending[:-1] + ending[-1].translate(LONG)
        if case == 'ABL' and ending.endswith('a'):
            return ending[:-1] + 'ā'
        if decl == '4' and case == 'GEN' and ending == 'us':
            return 'ūs'
        if decl == '5' and ending == 'e':
            return 'ē'
    return ending


def verbal_length(ending, cls, tense, mood):
    if ending in ('i', 'o', 'eo', 'ero', 'bo', 'abo', 'ebo'):
        return ending[:-1] + ending[-1].translate(LONG)
    if tense == 'PERF':
        return {'isti':'istī', 'erunt':'ērunt', 'ere':'ēre'}.get(ending, ending)
    if mood == 'INF':
        return {('11','are'):'āre', ('11','ari'):'ārī', ('21','ere'):'ēre',
                ('21','eri'):'ērī', ('34','ire'):'īre', ('34','iri'):'īrī'}.get((cls,ending), ending)
    if tense == 'IMPF' and mood == 'IND':
        ending = re.sub('^[ae](?=b)', lambda m: m[0].translate(LONG), ending)
    if mood == 'IND' and tense == 'PRES' and cls in ('11','21','34'):
        if ending.endswith(('s','mus','tis','tur','mur','mini')) and ending[0] in 'aei':
            ending = ending[0].translate(LONG) + ending[1:]
    if mood == 'SUB' and tense == 'IMPF' and cls in ('11','21','34') and ending[1:2] == 'r':
        ending = ending[0].translate(LONG) + ending[1:]
    return ending


# Each rule has a source stem slot, an ending, a feature bundle and a
# preference. Zero class and subclass numbers are source wildcards.
RULES = defaultdict(list)
for line in lines('INFLECTS.LAT'):
    row = line.partition('--')[0].split()
    if not row or row[0] in ('ADV','PREP','INTERJ','CONJ'):
        continue
    tag, d, variant = row[:3]
    slot = dict(V=8, VPAR=9, ADJ=7, NUM=7).get(tag, 6)
    ending = row[slot+2].replace('j','i') if row[slot+1] != '0' else ''
    assert len(ending) == int(row[slot+1])
    rank = int(row[-1] != 'A') + int(row[-2] != 'X')
    RULES['V' if tag in ('VPAR','SUPINE') else tag].append(
        (tag, d, variant, row[3:slot], int(row[slot])-1, ending, rank))


@cache
def paradigm(pos, cls, kind, person, suffix):
    if pos == 'ADV':
        for_degree = ['POS','COMP','SUPER'] if kind == 'X' else [kind]
        return [(i, '', features(Degree=DEGREE[k]), 0) for i,k in enumerate(for_degree)]
    if pos in ('PREP','INTERJ','CONJ'):
        return [(0, '', features(Case=kind.title() if pos == 'PREP' else ''), 0)]
    result = []
    for tag,d,v,attrs,index,end,rank in RULES[pos]:
        if d not in ('0',cls[0]) or v not in ('0',cls[1]):
            continue
        if pos == 'PRON' and d == '1' and v != cls[1]:
            continue  # separate qu-/cu- rows for the common oblique cases
        if tag == 'V':
            tense,voice,mood,p,num = attrs
            if kind == 'DEP' and voice != 'PASSIVE':
                continue
            if kind == 'SEMIDEP' and (voice == 'PASSIVE' or index == 2):
                continue
            if kind == 'IMPERS' and p != '0' and (p,num) != ('3','S'):
                continue
            if cls[0] == '8' and d == '0':
                continue
            end = verbal_length(end,cls,tense,mood)
            f = features(Mood=dict(IND='Ind',SUB='Sub',IMP='Imp').get(mood),
                         Number=NUMBER.get(num), Person=p if p != '0' else None,
                         Tense=TENSE.get(tense), Voice={'ACTIVE':'Act','PASSIVE':'Pass'}.get(voice),
                         VerbForm={'INF':'Inf','X':None}.get(mood,'Fin'))
        else:
            case,num,gender = attrs[:3]
            extra = {}
            if tag == 'N':
                if gender not in ('X',kind) and kind != 'X' and not (gender=='C' and kind in 'MF'):
                    continue
                gender = kind if kind != 'X' else gender
            elif tag == 'ADJ':
                if kind not in ('X',attrs[3]) and attrs[3] != 'X':
                    continue
                extra['Degree'] = DEGREE.get(attrs[3])
                if cls == '00':
                    index = 0
            elif tag == 'NUM':
                if kind != 'X' and attrs[3] != kind:
                    continue
                extra['NumType'] = dict(CARD='Card',ORD='Ord',DIST='Dist',ADVERB='Mult')[attrs[3]]
                if kind != 'X':
                    index = 0
            elif tag == 'PRON':
                if suffix == 'cum' and case != 'ABL':
                    continue
                extra['PronType'] = dict(PERS='Prs',REFLEX='Prs',REL='Rel',INTERR='Int',
                                         INDEF='Ind',DEMONS='Dem').get(kind)
                if kind == 'REFLEX':
                    extra['Reflex'] = 'Yes'
                extra['Person'] = person
            elif tag == 'SUPINE':
                if cls[0] == '5':
                    continue
                extra['VerbForm'] = 'Sup'
            elif tag == 'VPAR':
                tense,voice = attrs[3:5]
                if cls[0] == '5' and (tense != 'FUT' or voice != 'ACTIVE'):
                    continue
                extra.update(VerbForm='Gdv' if (tense,voice)==('FUT','PASSIVE') else 'Part',
                             Tense=TENSE[tense], Voice='Act' if voice=='ACTIVE' else 'Pass')
                if end.startswith('ur'):
                    end = 'ū' + end[1:]
                if end in ('ans','ens'):
                    end = end[0].translate(LONG) + 'ns'
            if tag == 'PRON' and cls[0] == '5':
                end = {'e':'ē','os':'ōs','obis':'ōbīs','ei':'eī','ui':'uī'}.get(end,end)
            else:
                end = nominal_length(end,case,num,d)
            if suffix == 'dam' and end.endswith('m'):
                end = end[:-1]+'n'
            end += suffix
            base = dict(Case=case.title() if case != 'X' else None, Number=NUMBER.get(num))
            if extra.get('VerbForm') == 'Gdv' and gender=='N' and num=='S' and case in ('GEN','DAT','ACC','ABL'):
                result.append((index,end,features(Case=case.title(),VerbForm='Ger'),rank))
            if case in ('VOC','LOC'):
                rank += 2
            # Expand common endings for agreement. Personal pronouns have
            # no lexical gender and nouns keep their dictionary gender.
            genders = [gender]
            if tag in ('ADJ','VPAR','NUM','PRON') and case != 'X':
                if tag == 'PRON' and cls[0] == '5':
                    genders = ['X']
                elif gender in ('C','X'):
                    genders = 'MF' if gender == 'C' else 'MFN'
            for g in genders:
                result.append((index,end,features(**base,Gender=GENDER.get(g),**extra),rank))
            continue
        result.append((index,end,f,rank))
    return sorted(result,key=lambda r:r[-1])


def headword(pos, cls, kind, stems, suffix, rules):
    if pos == 'PRON' and cls[0] == '1':
        if suffix:
            base = 'quis' if suffix in ('que','nam','piam','quam') else 'qui'
            return base + suffix if suffix != 'cum' else 'qui'
        return stems[0] + ('is' if kind in ('INDEF','INTERR') else 'i')
    if pos == 'PRON' and cls == '54':
        return 'se'
    if pos == 'V' and cls == '73':
        return stems[0]+'o'
    if pos == 'V' and cls[0] == '8':
        return stems[0]+'o'
    if pos == 'N' and stems[0] == 'arm' and kind == 'N':
        return 'arma'
    def priority(rule):
        i,end,f,rank = rule
        if pos == 'V':
            return ('Mood=Ind' not in f,'Tense=Pres' not in f,'Number=Sing' not in f,
                    'Person=1' not in f,'Voice=Act' not in f,rank)
        return ('Case=Nom' not in f,'Number=Sing' not in f,
                'Gender=Fem' in f or 'Gender=Neut' in f,rank,i)
    i,end,_,_ = min(rules,key=priority)
    return (stems[i]+end).translate(SHORT)


# Intern sets of endings by stem. This stores a regular verb's common
# endings once for all verbs which follow the same conjugation.
banks = {}
lexicon = {}


def add(pos, lemma, citation, rank, stems, rules):
    groups = defaultdict(dict)
    for i,end,f,r in rules:
        groups[stems[i]].setdefault((end,f),r)
    fields = [POS[pos], lemma, citation if citation != lemma else '']
    for stem,group in groups.items():
        key = tuple((end,f,r) for (end,f),r in group.items())
        bank = banks.setdefault(key,len(banks))
        fields.append(f'{bank}:{stem}')
    line = ' '.join(fields)
    lexicon[line] = min(rank,lexicon.get(line,rank))


def compile_entry(pos, cls, kind, stems, rank, suffix=''):
    person = None
    if pos == 'PRON':
        if cls[0] == '5':
            person = '1' if stems[0] in ('ego','n') else '3' if kind=='REFLEX' else '2'
        elif cls == '41':
            person = '3'
        elif cls == '42':
            suffix = 'dem'
        elif cls[0] in '36':
            kind = 'DEMONS' if stems[0]!='ips' else 'X'
    rules = [r for r in paradigm(pos, cls, kind, person, suffix) if stems[r[0]] not in (None,'zzz')]
    if cls == '31' and pos == 'V':
        # The zero imperative in INFLECTS is limited to specific c-stems.
        short = stems[1].endswith(('dic','duc','fac'))
        rules = [r for r in rules if not (r[1] in ('','e') and 'Mood=Imp' in r[2]
                 and (not r[1] or short))]
    if pos == 'V' and cls == '62' and stems[0] != 'nol':
        rules = [r for r in rules if 'Mood=Imp' not in r[2]]
    if pos == 'V' and cls == '11' and stems[0] == 'd':
        rules = [(i,e.replace('ā','a') if e!='ās' else e,f,r) for i,e,f,r in rules]
    if not rules:
        return
    if pos == 'NUM' and kind == 'X':
        # The source puts cardinal, ordinal, distributive and adverbial
        # numerals on one row, even when they have unrelated stems.
        for index in range(4):
            group = [r for r in rules if r[0] == index]
            if group:
                lemma = headword(pos,cls,kind,stems,suffix,group)
                add(pos,lemma,lemma,rank,stems,group)
        return
    lemma = headword(pos,cls,kind,stems,suffix,rules)
    citation = lemma
    if pos == 'V':
        opts = [(('Tense=Pres' not in f,'Voice=Act' not in f,r),stems[i]+end)
                for i,end,f,r in rules if 'VerbForm=Inf' in f]
        if opts:
            citation = min(opts)[1].translate(SHORT)
        stems = list(stems)
        if cls == '31' and stems[1].endswith(('dic','duc','fac')):
            rules.append((1,'',features(Mood='Imp',Number='Sing',Person='2',Tense='Pres',
                                         VerbForm='Fin',Voice='Act'),0))
        if cls == '11':
            for index,tail,replacement in ((2,'av','āv'),(3,'at','āt')):
                if stems[index] == stems[0]+tail and stems[0] != 'd':
                    stems[index] = stems[0]+replacement
        if cls == '34' and stems[2] == stems[1]+'iv':
            stems[2] = stems[1]+'īv'
        # Distinguish common perfect stems from their present counterparts.
        if (lemma,stems[2]) in (('venio','ven'),('video','vid'),('facio','fec'),
                                 ('dico','dix'),('duco','dux'),('lego','leg'),('ago','eg')):
            stems[2] = re.sub('[aeiou]',lambda m:m[0].translate(LONG),stems[2],count=1)
        # Perfect syncopation before -s- and -r-, plus loss of v after i.
        perfect = stems[2]
        if perfect and perfect.endswith(('āv','ev','īv','iv','ov')) and cls[0]!='8':
            stems.append(perfect[:-1])
            stems.append(perfect[:-1].translate(SHORT))
            for i,end,f,r in rules.copy():
                if i != 2:
                    continue
                if end.startswith('is') or end.startswith(('er','ēr')) and perfect[-2] not in 'iī':
                    rules.append((4,end[1:],f,r+1))
                if perfect[-2] in 'iī':
                    rules.append((5,end,f,r+1))
    add(pos,lemma,citation,rank,stems,rules)


# An optional compact inventory for contextual analysis. Keep only
# accusatives whose noun readings all identify a person and which
# cannot be nominatives. P is the WORDS noun-kind field for a person.
personal_export = '--personal-objects' in sys.argv
object_kinds = defaultdict(set)
for line in lines('DICTLINE.GEN'):
    stems = tuple(line[i:i+19].strip().lower().replace('j','i') or None for i in range(0,76,19))
    pos,*attrs = line[76:100].split()
    freq = line[106]
    rank = 'ABCDEFGIN'.find(freq)
    if rank < 0:
        rank = 6
    suffix = ''
    if pos == 'PACK':
        suffix = re.search(r'w/-([a-z]+)',line[110:])[1]
        pos = 'PRON'
    if pos in ('PREP','ADV','CONJ','INTERJ'):
        cls,kind = '',next(iter(attrs),'')
    else:
        cls,kind = ''.join(attrs[:2]),attrs[2]
    if personal_export:
        if pos == 'N':
            for index, end, feats, _ in paradigm(pos, cls, kind, '', suffix):
                if stems[index] in (None, 'zzz'):
                    continue
                form = (stems[index] + end).translate(SHORT).replace('v','u')
                if 'Case=Nom' in feats:
                    object_kinds[form].add('Nom')
                if 'Case=Acc' in feats:
                    object_kinds[form].add(attrs[3])
        continue
    compile_entry(pos,cls,kind,stems,rank,suffix)

if personal_export:
    print('\n'.join(sorted(form for form, kinds in object_kinds.items()
                           if kinds == {'P'} and form.isalpha())))
    sys.exit(0)

# Standalone sum has a zero stem in est, esse, erat. The raw dictionary
# contains compounds but no entry for the unprefixed verb.
compile_entry('V','51','TO_BE',('s','','fu','fut'),0)
for lemma,citation,forms in [('volo','velle',['vīs','vult','vultis']),
                             ('malo','malle',['māvīs','māvult','māvultis'])]:
    for word,(person,num) in zip(forms,[('2','Sing'),('3','Sing'),('2','Plur')]):
        add('V',lemma,citation,0,[word],[(0,'',features(Mood='Ind',Number=num,
            Person=person,Tense='Pres',VerbForm='Fin',Voice='Act'),0)])
for form,case in [('dī','Nom'),('diī','Nom'),('dīs','Dat'),('dīs','Abl'),
                  ('diīs','Dat'),('diīs','Abl')]:
    add('N','deus','deus',0,[form],[(0,'',features(Case=case,Gender='Masc',Number='Plur'),0)])


def emit(name,rows):
    data = '\n'.join(rows)
    assert '$' not in data and "'" not in data
    if name.startswith('stems'):
        # Keep all stems and both lookup keys together. Suppletion and
        # short stems live in a small shared bucket under the empty key.
        buckets = defaultdict(list)
        for row in rows:
            _,_,lemma,citation,*parts = row.split(' ')
            keys = [lemma,citation or lemma] + [part.split(':')[1] for part in parts]
            prefixes = {k.translate(SHORT).replace('v','u')[:2] for k in keys}
            prefix = next(iter(prefixes)) if len(prefixes)==1 else ''
            buckets[prefix if len(prefix)==2 else ''].append(row)
        content = '{\n' + ''.join(
            f"  '{key}': '''\n" + '\n'.join(group) + "\n''',\n"
            for key,group in sorted(buckets.items())) + '}'
    else:
        content = "'''\n" + data + "\n'''"
    text = f"""// Generated by tool/words.py from William A. Whitaker's WORDS.
// See that file for pinned sources, permission and reproduction.
part of 'words.dart';

const _{name} = {content};
"""
    (OUT/f'words_{name}.dart').write_text(text,encoding='utf8')
    print(name,len(rows),len(text.encode()))


emit('endings',[' '.join(f'{r}:{end}:{f}' for end,f,r in key) for key in banks])
rows = [f'{rank} {line}' for line,rank in sorted(lexicon.items())]
emit('stems1',rows[:len(rows)//2])
emit('stems2',rows[len(rows)//2:])
