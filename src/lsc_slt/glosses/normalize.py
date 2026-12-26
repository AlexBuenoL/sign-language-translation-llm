"""
Script for cleaning and normalizing the raw glosses extracted from the LSC corpus, 
based on the exploratory analysis conducted in the associated notebook.
The goal is to produce a refined list of unique glosses suitable for further processing 
and analysis. 
"""

import json
import re
from collections import defaultdict
from pathlib import Path

from lsc_slt.utils.paths import BASE_DIR

# Pre-compile regex patterns for performance
RE_DACTYLOLOGY = re.compile(r'DC[.:\-_]?\s*(.*)')
RE_QUOTES = re.compile(r'"([^"]+)"')
RE_PREFIX_AT = re.compile(r'^@')
RE_PREFIX_META = re.compile(r'^METÀFORA[:\s-]*')
RE_PREFIX_NP = re.compile(r'^NP[:\s-]*')
RE_PREFIX_SN = re.compile(r'^SN[:\s-]*')
RE_DIR_VERB_START = re.compile(r'^[123]+')
RE_DIR_VERB_END = re.compile(r'[123]+$')
RE_DIR_VERB_MID = re.compile(r'[123]+(?=-)')
RE_GESTURE_MARKER = re.compile(r'^G[\s-]+')
RE_HIDDEN_DACTYLOLOGY = re.compile(r'^([A-ZÇÀ-Ú]-)+[A-ZÇÀ-Ú]$')
RE_TRANSITIONS = re.compile(r'[><][0-9A-Z]*')
RE_GLOBAL_HANDSHAPES = re.compile(r'-(0E|1D|1M|2D|4D|5D|5E|8D|8E|0|1|2|3|4|5|6|7|8|9|A|B|BD|C|CE|D|E|F|G|I|J|L|M|Q|QE|S|T|Y|T-ANTIGA|T\.ANTIGA|SSI|G-SSI|U-SSI|Y-SSI|O-SSI)(?=-|$)')
RE_DOUBLE_HYPHENS = re.compile(r'--+')
RE_FINAL_CLEANUP = re.compile(r'-[0-9][A-Z]?(?=-|$)')

SUFFIXES = [ 
    r'-T-ANTIGA', r'-T\.ANTIGA', r'-ANTIGA', r'-ANTIGUA', r'\.REP',
    r'-REP', r'\.REP', r'-CNM NO', r'-CNM SI', r'-CIRCULAR', r'-LENTAMENT', r'-ARC',
    r'-BRAÇ', r'-CARA', r'-MÀ', r'-ULL', r'-ULLS', r'-NAS', r'-BOCA', r'-ORELLA', 
    r'-OÏDA', r'-COLL', r'-ESPATLLA', r'-PEU', r'-PANXA', r'-GENOLL', r'-DRETA', 
    r'-ESQUERRA', r'-CABELL', r'-CAMA', r'-FETGE', r'-COLZE', r'-PLANTA DEL PEU', 
    r'-PLANTA-DE', r'-AIXELLA', r'-LLENGUA', r'-COS', r'-OS', r'-AUDIÒFON', 
    r'-CAP', r'-GOT', r'-PLAT', r'-POLS', r'-NADÓ', r'-TEMPORAL', r'-SETMANA'
]
# Pre-compile suffix regexes dynamically
RE_SUFFIXES = [re.compile(suf + r'$') for suf in SUFFIXES]

CORRECTIONS = {
    "URGENCIÉS": "URGÈNCIES", "EXPLCIAR": "EXPLICAR", "CONTNUAR": "CONTINUAR",
    "COLUMNA VETEBRAL": "COLUMNA-VERTEBRAL", "TRATAMENT": "TRACTAMENT",
    "ÚLTIMANENT": "ÚLTIMAMENT", "ÙLTIMAMENT": "ÚLTIMAMENT", "AL-MATÌ": "AL-MATÍ",
    "ARTORISI": "ARTROSI", "AUDIÒFON": "AUDIFON", "AUTOBÚS": "AUTOBUS", "BÈ": "BÉ",
    "CADA-VEGADA-MÉS": "CADA-VEGADA-MES", "CANVIAR-D'-OPINIÓ": "CANVIAR-D'OPINIO",
    "DORMIR COM A TRONC": "DORMIR COM UN TRONC", "DORM COM UN TRONC": "DORMIR COM UN TRONC",
    "FARMÀCIA": "FARMACIA", "IMPLANTE-COCLEAR": "IMPLANT-COCLEAR", "MÉS-O-MNEYS": "MÉS-O-MENYS",
    "NOMÈS": "NOMÉS", "NADÒ": "NADÓ", "MÈS": "MÉS", "NO-EM-DÓNA-COMPTE": "NO-EM-DONA-COMPTE",
    "NÙMERO": "NÚMERO", "PEREFCTE": "PERFECTE", "PERQUÉ": "PERQUÈ", "SIGNIFCAR": "SIGNIFICAR",
    "TIROID": "TIROIDE", "TOSIR": "TOSSIR", "TOTA-DE-LA-VIDA": "TOTA-LA-VIDA",
    "TOTA-DE-VIDA": "TOTA-LA-VIDA", "VÓMIT": "VÒMIT", "ÙLTIM": "ÚLTIM",
    "DURÏCIES": "DURÍCIES", "DURÏCIES-PLANTA DEL PEU": "DURÍCIES-PLANTA-DEL-PEU",
    "POC-POC": "POC-A-POC", "CONSUMEIXES ALCOHOL?": "CONSUMEIXES-ALCOHOL",
    "TRENTA-CINC": "TRENTA-I-CINC", "VINT-CINC": "VINT-I-CINC", "VINT I CINC": "VINT-I-CINC",
    "VINT I VUIT": "VINT-I-VUIT", "COLUMNA VERTEBRAL": "COLUMNA-VERTEBRAL",
    "SEGURITAT-SOCIAL": "SEGURETAT-SOCIAL", "M,ENCANTA": "M'ENCANTA", "MÉS-MENYS": "MÉS-O-MENYS",
    "F-R-VOCATILZA": "VOCALITZA", "I--VOCATILZA": "VOCALITZA", "I--VOCATILZAR": "VOCALITZAR",
    "P---VOCATILZA": "VOCALITZA", "SANT-VOCATILZA": "SANT-VOCALITZA",
    "PASTILLA-VOCATILZA": "PASTILLA-VOCALITZA", "VOCATILZA": "VOCALITZA",
    "VOCATILZAR": "VOCALITZAR", "DORM-COM-UN-TRONC": "DORMIR-COM-UN-TRONC",
    "DORMIR-COM-A-TRONC": "DORMIR-COM-UN-TRONC", "RES-0-CIRCULAR": "RES",
    "ANTERIORMEN": "ANTERIORMENT", "BÉ-BO": "BÉ", "CERUMEN": "CERUM-COR-POLZE",
    "CERUMEN-COR-POLZE": "CERUM-COR-POLZE", "COM-VULGUI": "COM-VULGUIS", "CÒRRER": "CÓRRER",
    "D-ACORD": "D'ACORD", "DACTILOLOGIC-DESCONEGUT": "DACTILOLOGIA", "DACTIL·LOLOGIA": "DACTILOLOGIA",
    "DACTIL·LOLOGIA-DESCONEGUT": "DACTILOLOGIA", "DACTOLOGIA-DESCONEGUT": "DACTILOLOGIA",
    "DEPÉN": "DEPÈN", "DESCONGUT": "DESCONEGUT", "DOBLE-U": "DOBLE", "DÓNA'M": "DONA'M",
    "ESPERANÇA-R": "ESPERANÇA", "HAVR-NO": "HAVER-NO", "IBPROFENO": "IBUPROFENO",
    "IBUFEPRONO": "IBUPROFENO", "IBUPROFEO": "IBUPROFENO", "IBURPRNO": "IBUPROFENO",
    "IGUAL0": "IGUAL", "IGUA": "IGUAL", "INTERROMPIR": "INTERROMPRE", "IX-CLAVÍCULA": "IX-CLAVICULA",
    "M'ÉS-IGUAL": "M'ES-IGUAL", "MALALTIR": "MALALTIA", "MITJÀ-MOV": "MITJÀ",
    "MOSTADOR": "MOSTRADOR", "MOTIU-BM": "MOTIU", "MÉS-X": "MÉS", "PARCEMOL": "PARACETAMOL",
    "PIJTOR": "PITJOR", "PLATÀN": "PLÀTAN", "PODERE-NO": "PODER-NO", "PUJAR-ESCALA": "PUJAR-ESCALES",
    "N-O-LO": "NO", "O-P-Z": "O", "RELACCIONA": "RELACIONA", "RELACCIONAT": "RELACIONAT",
    "REPETIR-R": "REPETIR", "RUBÍ": "RUBI", "SENSE-N": "SENSE", "SO-U": "SO",
    "SÍNDROME-DE-USHER": "SINDROME-DE-USHER", "UNA-ALTA-VEGADA": "UNA-ALTRA-VEGADA"
}

def standardize_gloss(raw_gloss):
    """Encapsulates the normalization logic for a single gloss."""
    g = raw_gloss.strip('[]"').upper().replace('_', '-')
    
    if g.startswith('DC'):
        match = RE_DACTYLOLOGY.search(g)
        if match: g = match.group(1).strip()
            
    if '"' in g:
        match = RE_QUOTES.search(g)
        if match: g = match.group(1).strip()
            
    g = RE_PREFIX_AT.sub('', g)
    g = RE_PREFIX_META.sub('', g)
    g = RE_PREFIX_NP.sub('', g)
    g = RE_PREFIX_SN.sub('', g)
    
    if not g.startswith('IX'):
        g = RE_DIR_VERB_START.sub('', g)
        g = RE_DIR_VERB_END.sub('', g)
        g = RE_DIR_VERB_MID.sub('', g)
    g = RE_GESTURE_MARKER.sub('', g)
    
    if RE_HIDDEN_DACTYLOLOGY.match(g):
        g = g.replace('-', '')
    else:
        g = g.replace(' CNM NO', '-CNM NO').replace(' CNM SI', '-CNM SI').replace(' ARC', '-ARC')
        
        changed = True
        while changed:
            changed = False
            new_g = RE_TRANSITIONS.sub('', g)
            if new_g != g: g, changed = new_g, True
            
            new_g = RE_GLOBAL_HANDSHAPES.sub('', g)
            if new_g != g: g, changed = new_g, True

            for re_suf in RE_SUFFIXES:
                match = re_suf.search(g)
                if match:
                    g = re_suf.sub('', g)
                    changed = True
            
            new_g = RE_DOUBLE_HYPHENS.sub('-', g).strip('-')
            if new_g != g: g, changed = new_g, True
            
        g = g.replace(' ', '-').replace('?', '').replace('!', '')
        
    g = CORRECTIONS.get(g, g).strip('- ')
    
    changed = True
    while changed:
        new_g = RE_FINAL_CLEANUP.sub('', g)
        if new_g != g:
            g = new_g
        else:
            changed = False
            
    g = RE_DOUBLE_HYPHENS.sub('-', g).strip('-')
    return g

def build_stitching_maps(input_path, output_dir):
    """Processes the raw gloss list and returns bidirectional mapping dictionaries."""
    with open(input_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    raw_to_clean = {}
    clean_to_raw = defaultdict(set)
    
    for raw in raw_data:
        clean = standardize_gloss(raw)
        if clean:
            raw_to_clean[raw] = clean
            clean_to_raw[clean].add(raw)
        
    # Exports sets to sorted lists for serialization
    clean_to_raw_serializable = {k: sorted(list(v)) for k, v in clean_to_raw.items()}

    # Export artifacts
    out_dir = Path(output_dir)

    with open(out_dir / "raw_to_clean_map.json", "w", encoding="utf-8") as f:
        json.dump(raw_to_clean, f, ensure_ascii=False, indent=4)

    with open(out_dir / "clean_to_raw_map.json", "w", encoding="utf-8") as f:
        json.dump(clean_to_raw_serializable, f, ensure_ascii=False, indent=4)

    return raw_to_clean, clean_to_raw_serializable


def main():
    input_file = f"{BASE_DIR}/data/raw_glosses.json"
    output_dir = f"{BASE_DIR}/data"

    forward_map, reverse_map = build_stitching_maps(input_file, output_dir)
    
    print(f"Total raw glosses mapped: {len(forward_map)}")
    print(f"Total canonical lemmas established: {len(reverse_map)}")


if __name__ == "__main__":
    main()
