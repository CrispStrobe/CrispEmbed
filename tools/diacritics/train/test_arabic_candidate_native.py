"""Optional synthetic CPU export and native round-trip for the Arabic prose candidate."""
from pathlib import Path
import sys
import tempfile

import arabic_candidate as candidate


def check(library):
    import torch
    from arabic import train

    if torch.cuda.is_available():
        raise ValueError("use a CPU worker for this check")

    def row(text, partial=False):
        return candidate.passage(dict(ref="fixture", text=text, grammatical_endings=[[0, 0]]), partial)

    groups = {
        "train": ("train", [row("قَلَمٌ، كِتاب؟"), row("رَدّ رَدَّ", True)]),
        "dev": ("dev", [row("شَمْسٌ، بَابٌ.")]),
        "test": ("test", [row("نَهْرٌ، بَيْتٌ؟")]),
    }
    report = {"sources": {"test": {"domain": "modern-msa"}}}
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        train(groups, folder, 1, 64, encode=candidate.encode, ids=candidate.CANDIDATE_IDS,
              spaces=set(map(ord, candidate.SPACES)), candidate=True)
        models = [(kind, folder / f"arabic-{kind}.gguf") for kind in ("f32", "f16", "q8_0")]
        scores = candidate.score(groups, report, library, models)
        for kind, _ in models:
            totals = scores[kind]["domains"]["modern-msa"]
            if (totals["complete_words"], totals["grammatical_total"], totals["other_final_total"],
                    totals["internal_total"]) != (2, 1, 2, 3):
                raise ValueError(f"{kind} changed the evaluation denominator")
            print(kind, scores[kind]["sha256"], "native round-trip passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
