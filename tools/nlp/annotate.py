"""Generate silver annotations on the licensed raw inputs. See tools/nlp/README.md."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

import stanza
from fit import normalized
from train import POS, REL, NER

PACKAGES = {"grc": "perseus", "la": "ittb", "fa": "perdt"}
# High-precision seed lists. These are incomplete weak labels, including on test.
SEEDS = {
    "la": {
        "PER": "Caesar Cicero Marcus Tullius Brutus Pompeius Augustus Alexander Nero Antonius Catilina Hannibal Vergilius Plato Socrates Aristoteles Petrus Paulus Iesus Christus Maria David Adam Abraham Moyses Augustinus Hieronymus Ambrosius Gregorius",
        "LOC": "Roma Italia Gallia Britannia Graecia Germania Hispania Africa Asia Aegyptus Athenae Carthago Troia Hierusalem Ierusalem Syria Iudaea Galilaea Israel Sicilia Tiberis Rhenus",
        "ORG": "senatus",
    },
    "grc": {
        "PER": "Σωκράτης Ἀριστοτέλης Πλάτων Γλαύκων Ἀδείμαντος Θρασύμαχος Κρίτων Φαίδων Ἀλκιβιάδης Πρωταγόρας Ὅμηρος Ζεύς Ἀχιλλεύς Ἰησοῦς Χριστός Μαρία Μαριάμ Πέτρος Παῦλος Ἰωάννης Ἰάκωβος Μωϋσῆς Μωυσῆς Ἀβραάμ Δαυίδ Σίμων Ἰούδας Ἡρῴδης Ἰωσήφ Ἰσαάκ Ἰακώβ Πιλᾶτος",
        "LOC": "Ἀθῆναι Ἑλλάς Σπάρτη Ἀσία Ῥώμη Κόρινθος Ἔφεσος Ἰσραήλ Ἰερουσαλήμ Ἱεροσόλυμα Ἰουδαία Γαλιλαία Αἴγυπτος Ἰορδάνης Σαμάρεια Ναζαρέτ Βηθλέεμ Συρία",
        "ORG": "Συνέδριον",
    },
}


def key(word, lang):
    return "".join(
        c
        for c in unicodedata.normalize("NFD", normalized(word, lang).casefold())
        if not unicodedata.combining(c)
    )


def annotate(lang):
    stem = PACKAGES[lang]
    processors = dict.fromkeys(("pos", "lemma", "depparse"), stem + "_nocharlm")
    processors["tokenize"] = stem
    if lang == "fa":
        processors["ner"] = "arman"
    pipeline = stanza.Pipeline(
        lang,
        package=None,
        processors=processors,
        tokenize_pretokenized=True,
        download_method=None,
        use_gpu=True,
    )
    names = {
        key(w, lang): tag
        for tag, words in SEEDS.get(lang, {}).items()
        for w in words.split()
    }
    raw = Path(lang + ".raw")
    seen, rows, counts = set(), [], Counter()
    for row in sorted(
        map(json.loads, raw.read_text().splitlines()),
        key=lambda r: ("test", "dev", "train").index(r[0]),
    ):
        words = row[2]
        signature = tuple(normalized(w, lang) for w in words)
        if (
            signature in seen
            or not all(signature)
            or not 1 <= len(words) <= 128
            or any(w.split() != [w] for w in words)
        ):
            counts["excluded"] += 1
            continue
        seen.add(signature)
        rows.append(row)
    rows.sort(key=lambda r: len(r[2]))
    target = Path(lang + ".jsonl")
    with target.open("w") as out:
        for i in range(0, len(rows), 128):
            batch = rows[i : i + 128]
            doc = pipeline([r[2] for r in batch])
            for sent, (part, domain, words, gold) in zip(
                doc.sentences, batch, strict=True
            ):
                if [w.text for w in sent.words] != words:
                    raise ValueError("Teacher changed token boundaries")
                labels = []
                for j, (tok, w) in enumerate(zip(sent.tokens, sent.words, strict=True)):
                    pos = (gold and gold[j]) or w.upos
                    rel = w.deprel.split(":")[0]
                    if lang == "fa":
                        entity = (tok.ner or "O").split("-")[-1].upper()
                        if entity == "PERS":
                            entity = "PER"
                    else:
                        entity = names.get(
                            key(w.lemma or "", lang), names.get(key(w.text, lang), "O")
                        )
                    counts[part + "/" + domain] += 1
                    if gold and gold[j] in POS:
                        counts[part + "/gold_pos"] += 1
                    if entity in NER[1:]:
                        counts[part + "/" + entity] += 1
                    labels.append(
                        [
                            POS.index(pos) if pos in POS else -100,
                            REL.index(rel if rel in REL else "other"),
                            NER.index(entity if entity in NER else "O"),
                            w.head - 1 if w.head else -100,
                        ]
                    )
                print(
                    json.dumps([part, domain, words, labels], ensure_ascii=False),
                    file=out,
                )
            if i % 1024 == 0:
                print(i, len(rows), flush=True)
    if not any(counts["train/" + tag] for tag in NER[1:]):
        raise ValueError("No entity labels found. Check the teacher tagset.")
    receipt = dict(
        stanza=stanza.__version__,
        processors=processors,
        counts=counts,
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (raw, target)
        },
    )
    target.with_suffix(".annotation.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=PACKAGES)
    annotate(parser.parse_args().language)
