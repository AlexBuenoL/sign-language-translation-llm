import xml.etree.ElementTree as ET
import json
from pathlib import Path

def load_map(map_path):
    with open(map_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_time_slots(root):
    """Maps ELAN time slot IDs to their integer millisecond values."""
    time_slots = {}
    for ts in root.iter('TIME_SLOT'):
        ts_id = ts.attrib.get('TIME_SLOT_ID')
        ts_val = int(ts.attrib.get('TIME_VALUE', 0))
        time_slots[ts_id] = ts_val
    return time_slots

def extract_annotations(root, target_tier, time_slots):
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
        
def prepare_dataset(eaf_dir, map_path, output_path):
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
    
    print(f"\n\nDataset generated successfully")
    print(f"Total processed sentences: {len(dataset)}")
    if missing_mappings:
        print(f"Note: {len(missing_mappings)} raw glosses were ignored because they lacked a clean mapping.")

if __name__ == "__main__":
    EAF_DIR = "/home/usuaris.new/alex.bueno/i2r/lsc-upf"
    MAP_FILE = "/home/usuaris.new/alex.bueno/stitching/data/raw_to_clean_map.json"
    OUTPUT_FILE = "/home/usuaris.new/alex.bueno/stitching/data/t2g_dataset.jsonl"
    
    prepare_dataset(EAF_DIR, MAP_FILE, OUTPUT_FILE)