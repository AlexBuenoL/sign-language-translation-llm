"""
Stage 1a: collect the unique raw glosses of every LSC-UPF .eaf file (both gloss tiers) -> data/raw_glosses.json.

Usage (cluster):  python -m lsc_slt.glosses.extract_raw
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from lsc_slt.utils.paths import BASE_DIR, LSC_UPF_DIR


def extract_unique_glosses(raw_dir: str | Path) -> list[str]:
    """Sorted unique annotation values of both gloss tiers over every .eaf file below raw_dir."""
    raw_path = Path(raw_dir)
    eaf_files = list(raw_path.rglob("*.eaf"))

    # Set to enforce uniqueness
    unique_glosses = set()
    target_tiers = ['Glossa mà activa', 'Glossa mà passiva']

    print(f"Found {len(eaf_files)} .eaf files. Extracting glosses...")

    for i, eaf_path in enumerate(eaf_files):
        print(f"\rProcessing {i+1}/{len(eaf_files)}...", end="", flush=True)
        try:
            tree = ET.parse(eaf_path)
            root = tree.getroot()

            for tier in root.iter('TIER'):
                if tier.attrib.get('TIER_ID') in target_tiers:
                    # Look for all ANNOTATION_VALUE tags within these tiers
                    for val in tier.iter('ANNOTATION_VALUE'):
                        if val.text and val.text.strip():
                            # Keep original case for the LLM mapping pass
                            unique_glosses.add(val.text.strip())

        except ET.ParseError:
            print(f"\nSkipping {eaf_path} - XML parsing error.")
        except Exception as e:
            print(f"\nError reading {eaf_path}: {e}")

    # Convert to a sorted list for readability
    sorted_glosses = sorted(list(unique_glosses))
    return sorted_glosses


def main() -> None:
    output_file = f"{BASE_DIR}/data/raw_glosses.json"      # read by glosses/normalize.py
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    # Extract and count
    gloss_list = extract_unique_glosses(LSC_UPF_DIR)
    if not gloss_list:
        sys.exit(f"\nNo glosses found below {LSC_UPF_DIR}; {output_file} was not changed.")

    print("\n\nExtraction complete!")
    print(f"Total unique raw glosses found: {len(gloss_list)}")

    # Save to JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(gloss_list, f, ensure_ascii=False, indent=4)

    print(f"Saved unique list to: {output_file}")


if __name__ == "__main__":
    main()

