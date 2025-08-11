#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unidad 2: Reglas de asociación en redes sociales
Proyecto: Reglas de asociación sobre hashtags usados juntos

Objetivo: Analizar combinaciones comunes de hashtags con Apriori.

Entrega incluida por este script:
1) Preprocesamiento del texto
2) Extracción de hashtags
3) Generación de reglas de asociación (soporte, confianza, lift)
4) Conclusiones automáticas sobre tendencias/temas comunes

Uso sugerido:
    python apriori_hashtags.py --input tweets.csv --col text --min_support 0.05 --min_conf 0.3 --min_lift 1.0

Si no proporcionas un CSV, el script usa un dataset simulado.

Salida:
- frequent_itemsets.csv
- association_rules.csv
- conclusiones.txt (resumen de tendencias)

Requisitos: solo Python estándar (sin dependencias externas).

Autor: (tu nombre)
"""

from __future__ import annotations
import argparse
import csv
import os
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable, List, Set, Tuple, Dict

# -------------------------------
# 1) Preprocesamiento de texto
# -------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+", re.IGNORECASE)
HASHTAG_RE = re.compile(r"#([\w_]+)", re.UNICODE)
EXTRA_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normaliza texto: minúsculas, quita URLs/mentions, elimina acentos y ruido.
    Conserva los '#' para detectar hashtags y luego los extrae por separado.
    """
    if not isinstance(text, str):
        return ""
    t = text.strip()
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = t.replace("RT ", " ")  # quita indicador de retweet común
    # normaliza acentos
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    # mantiene letras/numeros/#/_ y espacios; elimina otros signos
    t = re.sub(r"[^#\w\s_]", " ", t, flags=re.UNICODE)
    t = t.lower()
    t = EXTRA_WS_RE.sub(" ", t).strip()
    return t


# -------------------------------
# 2) Extracción de hashtags
# -------------------------------

def extract_hashtags(text: str) -> List[str]:
    """Devuelve hashtags sin '#', en minúsculas. E.g., '#Viaje' -> 'viaje'."""
    if not text:
        return []
    return [m.group(1).lower() for m in HASHTAG_RE.finditer(text)]


# -------------------------------
# Utilidades
# -------------------------------

def load_tweets_from_csv(path: str, col: str) -> List[str]:
    tweets: List[str] = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if col not in reader.fieldnames:
            raise ValueError(f"La columna '{col}' no existe en el CSV. Columnas disponibles: {reader.fieldnames}")
        for row in reader:
            tweets.append(row.get(col, ""))
    return tweets


def build_transactions(tweets: Iterable[str]) -> List[Set[str]]:
    """De una lista de textos, produce transacciones (sets de hashtags por tweet)."""
    tx: List[Set[str]] = []
    for t in tweets:
        norm = normalize_text(t)
        tags = set(extract_hashtags(norm))
        if tags:  # ignora tweets sin hashtags
            tx.append(tags)
    return tx


# -------------------------------
# 3) Apriori (implementación ligera sin dependencias)
# -------------------------------

Itemset = Tuple[str, ...]


def apriori(transactions: List[Set[str]], min_support: float) -> Dict[Itemset, float]:
    """Devuelve diccionario {itemset_ordenado: soporte} con soporte en [0,1]."""
    n_tx = len(transactions)
    if n_tx == 0:
        return {}

    # 1-itemsets
    item_counts: Counter[str] = Counter()
    for t in transactions:
        item_counts.update(t)

    Lk: Dict[Itemset, float] = {tuple(sorted([i])): c / n_tx for i, c in item_counts.items() if c / n_tx >= min_support}
    freq: Dict[Itemset, float] = dict(Lk)
    k = 2

    while Lk:
        # Candidatos por join: une itemsets frecuentes de tamaño k-1 que compartan prefijo
        prev_itemsets = sorted(Lk.keys())
        candidates: Set[Itemset] = set()
        for i in range(len(prev_itemsets)):
            for j in range(i + 1, len(prev_itemsets)):
                a, b = prev_itemsets[i], prev_itemsets[j]
                if a[:-1] == b[:-1]:
                    cand = tuple(sorted(set(a) | set(b)))
                    if len(cand) == k:
                        # poda: todos sus (k-1)-subconjuntos deben ser frecuentes
                        all_subfreq = all(tuple(sorted(s)) in Lk for s in combinations(cand, k - 1))
                        if all_subfreq:
                            candidates.add(cand)
                else:
                    break

        # Contar soporte de candidatos
        cand_counts: Counter[Itemset] = Counter()
        for t in transactions:
            for cand in candidates:
                if set(cand).issubset(t):
                    cand_counts[cand] += 1

        Lk = {cand: cnt / n_tx for cand, cnt in cand_counts.items() if cnt / n_tx >= min_support}
        freq.update(Lk)
        k += 1

    return freq


# -------------------------------
# 4) Generación de reglas
# -------------------------------

def generate_rules(freq_itemsets: Dict[Itemset, float], min_conf: float = 0.3, min_lift: float = 1.0) -> List[Dict[str, object]]:
    """Genera reglas X=>Y con confianza y lift mínimos. Devuelve lista de dicts."""
    # Index de soporte para acceso rápido
    support = freq_itemsets
    rules = []

    # Considera itemsets de tamaño >= 2
    for itemset, sup_xy in support.items():
        if len(itemset) < 2:
            continue
        items = set(itemset)
        # todas las particiones no vacías X | Y del itemset
        for r in range(1, len(itemset)):
            for antecedent in combinations(itemset, r):
                antecedent = tuple(sorted(antecedent))
                consequent = tuple(sorted(items - set(antecedent)))
                sup_x = support.get(antecedent)
                sup_y = support.get(consequent)
                if sup_x is None or sup_y is None or sup_x == 0:
                    continue
                conf = sup_xy / sup_x
                lift = conf / sup_y if sup_y > 0 else 0.0
                if conf >= min_conf and lift >= min_lift:
                    rules.append({
                        "antecedent": antecedent,
                        "consequent": consequent,
                        "support": round(sup_xy, 6),
                        "confidence": round(conf, 6),
                        "lift": round(lift, 6)
                    })
    # Ordena reglas por lift desc, luego confianza desc
    rules.sort(key=lambda r: (r["lift"], r["confidence"]), reverse=True)
    return rules


# -------------------------------
# 5) Conclusiones automáticas
# -------------------------------

def build_conclusions(transactions: List[Set[str]], rules: List[Dict[str, object]], top_k: int = 10) -> str:
    lines = []
    n_tx = len(transactions)
    lines.append(f"Total de tweets con hashtags: {n_tx}")
    lines.append(f"Total de reglas generadas: {len(rules)}\n")

    # Tendencias por hashtags más frecuentes
    tag_counts = Counter(tag for tx in transactions for tag in tx)
    top_tags = tag_counts.most_common(min(10, len(tag_counts)))
    lines.append("Hashtags más frecuentes:")
    for tag, c in top_tags:
        lines.append(f"  - #{tag}: {c} ocurrencias")

    # Principales reglas (por lift)
    lines.append("\nPrincipales reglas (por lift):")
    for r in rules[:top_k]:
        ant = ", ".join(f"#{a}" for a in r["antecedent"]) or "(vacío)"
        con = ", ".join(f"#{c}" for c in r["consequent"]) or "(vacío)"
        lines.append(f"  - {ant}  =>  {con} | soporte={r['support']:.3f}, confianza={r['confidence']:.3f}, lift={r['lift']:.3f}")

    # Temas comunes: agrupa por co-ocurrencias en reglas
    theme_counter: Counter[str] = Counter()
    for r in rules[: max(30, top_k)]:
        for t in set(list(r["antecedent"]) + list(r["consequent"])):
            theme_counter[t] += 1
    if theme_counter:
        lines.append("\nTemas comunes sugeridos por las reglas:")
        for t, c in theme_counter.most_common(min(10, len(theme_counter))):
            lines.append(f"  - #{t} aparece en {c} reglas destacadas")

    lines.append("\nInterpretación sugerida:")
    lines.append("  • Los hashtags con mayor lift indican combinaciones más fuertes de lo esperado por azar.")
    lines.append("  • Úsalos para campañas: publicar contenidos que combinen estos hashtags puede mejorar el alcance.")
    return "\n".join(lines)


# -------------------------------
# 6) Dataset simulado (fallback)
# -------------------------------

def simulated_tweets() -> List[str]:
    return [
        "Amaneciendo en la playa #cancun #viaje #caribe",
        "Snorkel increíble hoy! #cancun #snorkel #aventura",
        "Ofertas en tours #descuento #viaje #cancun",
        "Comida local deliciosa #foodie #mexico #cancun",
        "Noche de fiesta #cancun #nightlife #fiesta",
        "Consejos para viajar ligero #viaje #tips #mochila",
        "El mar está perfecto #caribe #playa #cancun",
        "Explorando ruinas mayas #tulum #historia #mexico",
        "Ruta de cenotes #aventura #nature #mexico",
        "Café con vista #cancun #relax #sunrise",
        "Imperdible: Chichén Itzá #yucatan #historia #mexico",
        "Promo verano #descuento #verano #viaje",
        "Kayak al amanecer #aventura #kayak #playa",
        "Guía de restaurantes #foodie #tips #cancun",
        "Día de spa #relax #verano #cancun",
    ]


# -------------------------------
# 7) Exportadores
# -------------------------------

def save_itemsets_csv(path: str, freq_itemsets: Dict[Itemset, float]):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["itemset", "support"])
        for items, sup in sorted(freq_itemsets.items(), key=lambda x: (len(x[0]), x[1]), reverse=True):
            w.writerow([" ".join(items), f"{sup:.6f}"])


def save_rules_csv(path: str, rules: List[Dict[str, object]]):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["antecedent", "consequent", "support", "confidence", "lift"])
        for r in rules:
            ant = " ".join(r["antecedent"])  # sin '#'
            con = " ".join(r["consequent"])  # sin '#'
            w.writerow([ant, con, f"{r['support']:.6f}", f"{r['confidence']:.6f}", f"{r['lift']:.6f}"])


# -------------------------------
# 8) CLI principal
# -------------------------------

def main():
    parser = argparse.ArgumentParser(description="Apriori sobre hashtags en tweets")
    parser.add_argument("--input", type=str, default=None, help="Ruta a CSV con tweets")
    parser.add_argument("--col", type=str, default="text", help="Nombre de la columna con el texto (por defecto: text)")
    parser.add_argument("--min_support", type=float, default=0.15, help="Soporte mínimo (0-1)")
    parser.add_argument("--min_conf", type=float, default=0.4, help="Confianza mínima (0-1)")
    parser.add_argument("--min_lift", type=float, default=1.0, help="Lift mínimo (>=1 sugiere asociación positiva)")
    parser.add_argument("--outdir", type=str, default=".", help="Directorio de salida para CSVs y conclusiones")

    args = parser.parse_args()

    # Carga de datos
    if args.input and os.path.exists(args.input):
        print(f"Leyendo CSV: {args.input} (columna='{args.col}')")
        tweets = load_tweets_from_csv(args.input, args.col)
    else:
        print("No se proporcionó CSV válido; usando dataset simulado.")
        tweets = simulated_tweets()

    # Construcción de transacciones
    transactions = build_transactions(tweets)
    print(f"Tweets totales: {len(tweets)} | Con hashtags: {len(transactions)}")

    if not transactions:
        print("No hay hashtags para analizar. Verifica tu archivo de entrada.")
        return

    # Apriori
    print(f"Ejecutando Apriori con min_support={args.min_support}...")
    freq_itemsets = apriori(transactions, args.min_support)
    print(f"Itemsets frecuentes encontrados: {len(freq_itemsets)}")

    # Reglas
    print(f"Generando reglas con min_conf={args.min_conf}, min_lift={args.min_lift}...")
    rules = generate_rules(freq_itemsets, args.min_conf, args.min_lift)
    print(f"Reglas generadas: {len(rules)}")

    # Guardar resultados
    os.makedirs(args.outdir, exist_ok=True)
    itemsets_path = os.path.join(args.outdir, "frequent_itemsets.csv")
    rules_path = os.path.join(args.outdir, "association_rules.csv")
    concl_path = os.path.join(args.outdir, "conclusiones.txt")

    save_itemsets_csv(itemsets_path, freq_itemsets)
    save_rules_csv(rules_path, rules)
    with open(concl_path, 'w', encoding='utf-8') as f:
        f.write(build_conclusions(transactions, rules))

    print(f"\nArchivos generados:\n - {itemsets_path}\n - {rules_path}\n - {concl_path}")
    print("Listo ✅")


if __name__ == "__main__":
    main()
