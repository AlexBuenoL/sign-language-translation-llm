import json
import xml.etree.ElementTree as ET
from pathlib import Path

from lsc_slt.utils.paths import BASE_DIR, LSC_UPF_DIR


def load_map(map_path: str | Path) -> dict[str, str]:
    """Raw gloss -> clean gloss."""
    with open(map_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_time_slots(root: ET.Element) -> dict[str, int]:
    """Maps ELAN time slot IDs to integer milliseconds. Slots without a time are left out, so annotations that use
    them are skipped (as in poses/extract_clips.py)."""
    time_slots = {}
    for ts in root.iter('TIME_SLOT'):
        ts_val = ts.attrib.get('TIME_VALUE')
        if ts_val is not None:
            time_slots[ts.attrib.get('TIME_SLOT_ID')] = int(ts_val)
    return time_slots

def extract_annotations(root: ET.Element, target_tier: str, time_slots: dict[str, int]) -> list[dict]:
    """Extracts annotations from a specific tier with their real time boundaries."""
    annotations = []
    for tier in root.iter('TIER'):
        if tier.attrib.get('TIER_ID') == target_tier:
            for ann in tier.iter('ALIGNABLE_ANNOTATION'):
                val_node = ann.find('ANNOTATION_VALUE')

                if val_node is not None and val_node.text:
                    ts1 = ann.attrib.get('TIME_SLOT_REF1')
                    ts2 = ann.attrib.get('TIME_SLOT_REF2')

                    if ts1 in time_slots and ts2 in time_slots:
                        start = time_slots[ts1]
                        end = time_slots[ts2]
                        text = val_node.text.strip()

                        if text:
                            annotations.append({
                                'start': start,
                                'end': end,
                                'mid': (start + end) / 2,
                                'text': text
                            })
    return annotations

def prepare_dataset(eaf_dir: str | Path, map_path: str | Path, output_path: str | Path) -> None:
    """Pair every Catalan translation span with the clean glosses whose midpoint lies inside it -> JSONL dataset."""
    raw_to_clean = load_map(map_path)
    eaf_files = list(Path(eaf_dir).rglob("*.eaf"))

    dataset = []
    missing_mappings = set()

    print(f"Found {len(eaf_files)} .eaf files...")

    for i, eaf_path in enumerate(eaf_files):
        print(f"\rProcessing file {i+1}/{len(eaf_files)}", end="", flush=True)
        try:
            tree = ET.parse(eaf_path)
            root = tree.getroot()

            time_slots = extract_time_slots(root)

            translations = extract_annotations(root, 'Traducció', time_slots)
            glosses_act = extract_annotations(root, 'Glossa mà activa', time_slots)
            glosses_pas = extract_annotations(root, 'Glossa mà passiva', time_slots)

            # Merge and sort chronologically by start time
            all_glosses = glosses_act + glosses_pas
            all_glosses.sort(key=lambda x: x['start'])

            for trad in translations:
                # Find all glosses whose temporal midpoint falls inside the translation sentence
                aligned_glosses = [
                    g for g in all_glosses
                    if trad['start'] <= g['mid'] <= trad['end']
                ]

                if not aligned_glosses:
                    continue

                clean_glosses = []
                for g in aligned_glosses:
                    raw = g['text']
                    clean = raw_to_clean.get(raw)

                    if clean:
                        clean_glosses.append(clean)
                    else:
                        missing_mappings.add(raw)

                if clean_glosses:
                    # Deduplicate contiguous identical lemmas
                    #  (handles 2-handed symmetric signs)
                    dedup_glosses = [clean_glosses[0]]
                    for cg in clean_glosses[1:]:
                        if cg != dedup_glosses[-1]:
                            dedup_glosses.append(cg)

                    gloss_sequence = " ".join(dedup_glosses)

                    dataset.append({
                        "translation": {
                            "ca": trad['text'],
                            "lsc": gloss_sequence
                        },
                        "metadata": {
                            "file": eaf_path.name,
                            "start_ms": trad['start'],
                            "end_ms": trad['end']
                        }
                    })

        except ET.ParseError:
            pass
        except Exception as e:
            print(f"\nError processing {eaf_path.name}: {e}")

    # Export to hugging face JSONL format
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, 'w', encoding='utf-8') as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print("\n\nDataset generated successfully")
    print(f"Total processed sentences: {len(dataset)}")
    if missing_mappings:
        print(f"Note: {len(missing_mappings)} raw glosses were ignored because they lacked a clean mapping.")


def main() -> None:
    prepare_dataset(LSC_UPF_DIR, f"{BASE_DIR}/data/raw_to_clean_map.json", f"{BASE_DIR}/data/t2g_dataset.jsonl")


if __name__ == "__main__":
    main()
