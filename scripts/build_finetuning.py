"""Gera os pares de fine-tuning (Fase 1, último passo -> usados na Fase 8).

Saída (formato chat, 1 JSON por linha):
  data/processed/telecom_finetuning_train.jsonl  <- split temporal "train"
  data/processed/telecom_finetuning_eval.jsonl   <- splits "val" + "test"
Uso:  .venv/Scripts/python.exe scripts/build_finetuning.py
"""

import json
import sys

from src.core.config import get_settings
from src.ml.data import add_target, drop_duplicate_relatos, filter_telecom, load_raw, temporal_split
from src.ml.finetuning import select_pairs, to_chat_record

sys.stdout.reconfigure(encoding="utf-8")
MIN_WORDS = 30  # resposta precisa ter conteúdo depois de tirar os pedidos de nota

settings = get_settings()
df = drop_duplicate_relatos(add_target(filter_telecom(load_raw(settings.paths.raw_data))))
df = temporal_split(df, settings.split.val_start, settings.split.test_start)
pairs = select_pairs(df, min_words=MIN_WORDS)

out_dir = settings.paths.processed_dir
files = {
    "train": (out_dir / "telecom_finetuning_train.jsonl", pairs["split"] == "train"),
    "eval": (out_dir / "telecom_finetuning_eval.jsonl", pairs["split"] != "train"),
}
for name, (path, mask) in files.items():
    with path.open("w", encoding="utf-8") as f:
        for r in pairs[mask].itertuples(index=False):
            rec = to_chat_record(r.relato, r.resposta, id=r.id, operadora=r.operadora)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{name:<5} {mask.sum():>4} pares -> {path.name}")

by_op = pairs.groupby(["operadora", "split"]).size().unstack(fill_value=0)
print(f"\nPor operadora x split:\n{by_op}")
words = pairs["resposta"].str.split().str.len()
print(f"\nPalavras na resposta: mediana {words.median():.0f}, máx {words.max()}")
print(
    f"Com [CLIENTE]: {pairs['resposta'].str.contains('[CLIENTE]', regex=False).sum()}  "
    f"com [ATENDENTE]: {pairs['resposta'].str.contains('[ATENDENTE]', regex=False).sum()}"
)

for r in pairs.sample(2, random_state=settings.seed).itertuples(index=False):
    print(f"\n{'=' * 70}\n[{r.operadora}] RELATO: {r.relato[:300]}\n\nRESPOSTA: {r.resposta[:700]}")
