"""Pares (relato -> resposta) para o fine-tuning QLoRA da Fase 8.

Decisões (Fase 1):
- Fonte: só respostas "Resolvido + nota 5" SEM "carta em anexo" (as demais são
  modelo pronto e não ensinam nada). A nota serve só de FILTRO, nunca vai ao modelo.
- Limpeza: ~1/3 dessas respostas só pede nota 5 ("me ajuda com metas"). Essas
  frases são removidas; se sobrar pouco conteúdo, o par sai.
- Privacidade: o dado bruto só anonimiza CPF/telefone (XXX). Nomes de cliente e
  atendente viram [CLIENTE]/[ATENDENTE] (o modelo vai para um demo público).
- Enquadramento: o modelo gera RASCUNHO para um atendente humano revisar, pois as
  respostas reais descrevem ações (estorno, bônus) que o modelo não pode executar.
"""

import re
from collections import Counter

import pandas as pd

CLIENT = "[CLIENTE]"
AGENT = "[ATENDENTE]"

SYSTEM_PROMPT = (
    "Você é um assistente que redige rascunhos de resposta a reclamações de "
    "clientes de operadoras de telecomunicações. Escreva de forma cordial e "
    "objetiva, tratando do problema relatado. O rascunho será revisado por um "
    "atendente humano, que confirma as ações descritas antes do envio."
)

ATTACHMENT_RE = r"anexo|carta"

# ---------- limpeza ----------
# Frase inteira (até . ! ? ou quebra de linha) que contenha um pedido de avaliação.
_PLEA_RE = re.compile(
    r"[^.!?\n]*(?:nota\s*5|nota\s*m[aá]xima|sua\s+nota|avalia[çc][aã]o|feedback|"
    r"resolvid[oa]\s*[-:]?\s*sim|resolutividade|metas|contar\s+com\s+sua\s+ajuda|"
    r"dar\s+a\s+baixa|pesquisa\s+de\s+satisfa|resolvi\s+a?\s*sua\s+demanda|"
    r"algo\s+mais\s+(?:que\s+eu\s+)?possa\s+ajudar|atribuir\s+(?:uma\s+)?nota|"
    r"nota\s+ao\s+meu|campanha|conto\s+com\s+(?:a\s+)?sua|me\s+ajuda\s*\?|"
    r"marcar\s+(?:a\s+demanda\s+)?como\s+resolvid|nota\s+dada|me\s+ajuda\s+muito|"
    r"avaliar\s+(?:o\s+)?(?:atendimento|resposta)|avaliando|essa\s+nota)[^.!?\n]*[.!?]*",
    re.IGNORECASE,
)
# Cabeçalho de carta: linhas de CPF/protocolo/nome e "Cidade, 26 de maio de 2023."
_HEADER_RE = re.compile(
    r"^[ \t]*(?:(?i:cpf|protocolo|nome\s+do\s+cliente)\b.*"
    r"|[A-ZÀ-Ú][^\n,]{2,30},[ \t]*\d{1,2}[ \t]+de[ \t]+\w+[ \t]+de[ \t]+\d{4}\.?[ \t]*)$\n?",
    re.MULTILINE,
)


def normalize_whitespace(text: str) -> str:
    """Tira espaços nas pontas das linhas e deixa no máximo 1 linha em branco."""
    lines = (re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def clean_response(text: str) -> str:
    """Remove pedidos de nota e cabeçalho de carta; normaliza espaços."""
    text = _PLEA_RE.sub("", text)
    text = _HEADER_RE.sub("", text)
    return normalize_whitespace(text)


# ---------- mascaramento de nomes ----------
_TOK = r"[A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç]+"
_NAME = rf"{_TOK}(?:(?:[ \t]+(?:d[aeo]s?|D[AEO]S?))?[ \t]+{_TOK}){{0,4}}"
_CONNECTORS = {"de", "da", "do", "das", "dos"}
_TITLES = {"sr", "sra", "senhor", "senhora", "dr", "dra"}
# Palavras com maiúscula que NÃO são nomes (saudação, área, operadora...).
_NOT_NAMES = set(
    """
    boa bom tarde noite dia tudo bem cliente clientes senhor senhora sr sra
    relacionamento equipe central atendimento ouvidoria tim vivo claro oi net
    telefônica telefonica embratel prezado prezada olá ola obrigado obrigada att
    atenciosamente sua seu conforme segue informamos sim não nao cpf protocolo
    consumidor linha plano fatura conta favor caro cara estou agradecemos
    assim mas porém porem contudo portanto entretanto primeiramente além ah
    premium whatsapp liguei me chamo meu minha nome sou eu
    """.split()
)

_GREETING_RE = re.compile(
    r"^[ \t]*(?i:prezad[oa]s?|ol[aá]|oi|bom\s+dia|boa\s+tarde|boa\s+noite|car[oa]|"
    rf"sra?\.?|senhora?)[ \t]*[:,]?[ \t]*(?:(?i:sra?|senhora?|dra?)\.?[ \t]+)?({_NAME})",
    re.MULTILINE,
)
_ALONE_RE = re.compile(rf"^[ \t]*({_NAME})[ \t]*,[ \t]*$", re.MULTILINE)  # "Ana,"
_COMMA_GREETING_RE = re.compile(  # "Beatriz, bom dia!"
    rf"^[ \t]*({_NAME})[ \t]*,[ \t]*(?i:bom\s+dia|boa\s+tarde|boa\s+noite|tudo\s+bem|ol[aá])",
    re.MULTILINE,
)
# Nome escrito em minúscula ("Olá marcos,", "Carlos Pereira lima,"): só aceito
# em contexto seguro = saudação + palavras + vírgula, ou linha "Nome ...," sozinha.
_LOOSE_WORD = r"[A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç]+"
_GREETING_LOOSE_RE = re.compile(
    r"^[ \t]*(?i:prezad[oa]s?|ol[aá]|oi|bom\s+dia|boa\s+tarde|boa\s+noite|car[oa])"
    rf"[ \t]*[:,]?[ \t]+({_LOOSE_WORD}(?:[ \t]+{_LOOSE_WORD}){{0,4}})[ \t]*,",
    re.MULTILINE,
)
_ALONE_LOOSE_RE = re.compile(
    rf"^[ \t]*({_TOK}(?:[ \t]+{_LOOSE_WORD}){{1,4}})[ \t]*,[ \t]*$", re.MULTILINE
)
_HEADER_NAME_RE = re.compile(rf"(?i:nome\s+do\s+cliente)[ \t]*:[ \t]*({_NAME})")
_SIGNATURE_RE = re.compile(
    rf"(?i:atenciosamente|att\.?|abra[çc]os|obrigad[oa])[ \t]*[,!.]?\s*({_NAME})"
)
_DASH_SIGNATURE_RE = re.compile(rf"({_TOK}(?:[ \t]+{_TOK})?)[ \t]*-[ \t]*(?i:relacionamento)")
_SELF_INTRO_RE = re.compile(rf"(?i:meu\s+nome\s+[ée]|me\s+chamo)[ \t]*:?[ \t]*({_NAME})")
# Título + nome em qualquer lugar: "Sr Rui", "Sra. Ana", "Sr (a). Pedro"
_TITLE_RE = re.compile(rf"\b(?i:sra?|senhora?)\b[ \t]*(?:\(a\))?\.?[ \t]*({_NAME})")


def _name_tokens(candidate: str) -> list[str]:
    """Tokens do nome até a primeira palavra que não é nome ("Maria Tudo" -> [Maria])."""
    out: list[str] = []
    toks = candidate.split()
    while toks and toks[0].lower().rstrip(".") in _TITLES:  # "Sr Rui" -> Rui
        toks.pop(0)
    for tok in toks:
        if tok.lower() in _NOT_NAMES:
            break
        out.append(tok)
    while out and out[-1].lower() in _CONNECTORS:
        out.pop()
    return [t for t in out if t.lower() not in _CONNECTORS and len(t) >= 3]


def _find(patterns: list[re.Pattern], text: str) -> set[str]:
    return {tok for p in patterns for m in p.finditer(text) for tok in _name_tokens(m.group(1))}


def _replace(text: str, tokens: set[str], placeholder: str) -> str:
    for tok in sorted(tokens, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(tok)}\b", placeholder, text, flags=re.IGNORECASE)
    # "[CLIENTE] [CLIENTE] [CLIENTE]" (nome completo) -> "[CLIENTE]"
    p = re.escape(placeholder)
    return re.sub(rf"{p}(?:[ \t]+{p})+", placeholder, text)


def mask_names(resposta: str, relato: str) -> tuple[str, str]:
    """Troca nomes de cliente/atendente por placeholders nos dois textos.

    Heurística por padrões (saudação, assinatura, "Nome do cliente:", "meu nome é").
    Não é NER: nome fora desses padrões pode escapar (limitação documentada).
    """
    clients = _find(
        [
            _GREETING_RE,
            _GREETING_LOOSE_RE,
            _ALONE_RE,
            _ALONE_LOOSE_RE,
            _COMMA_GREETING_RE,
            _HEADER_NAME_RE,
            _TITLE_RE,
        ],
        resposta,
    )
    clients |= _find([_SELF_INTRO_RE], relato)
    # Na RESPOSTA, "me chamo X" é o atendente se apresentando.
    agents = _find([_SIGNATURE_RE, _DASH_SIGNATURE_RE, _SELF_INTRO_RE], resposta) - clients
    out = []
    for text in (resposta, relato):
        out.append(_replace(_replace(text, clients, CLIENT), agents, AGENT))
    return out[0], out[1]


# ---------- texto pronto (boilerplate) ----------
def _sentences(text: str) -> list[str]:
    """Frases normalizadas: minúsculas e dígitos -> 0 (mesmo modelo com outra data = igual)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [re.sub(r"\d", "0", " ".join(p.lower().split())) for p in parts if p.strip()]


def original_word_counts(texts: list[str], min_repeats: int = 5) -> list[int]:
    """Palavras de cada texto que NÃO estão em frases repetidas em >= min_repeats textos.

    Ideia: frase que aparece em muitas respostas é texto pronto (saudação,
    fechamento, propaganda da ouvidoria). O que sobra é o conteúdo de verdade.
    """
    per_text = [_sentences(t) for t in texts]
    freq = Counter(s for sents in per_text for s in set(sents))
    return [sum(len(s.split()) for s in sents if freq[s] < min_repeats) for sents in per_text]


# ---------- seleção e formato ----------
def select_pairs(
    df: pd.DataFrame, min_words: int = 30, min_original_words: int = 25, min_repeats: int = 5
) -> pd.DataFrame:
    """Filtra os pares bons, mascara nomes e limpa. Espera colunas de add_target/split.

    min_words: tamanho mínimo da resposta limpa.
    min_original_words: mínimo de palavras fora de texto pronto (frases que se
    repetem em >= min_repeats respostas). Tira respostas "Restou alguma dúvida?".
    """
    keep = (
        (df["status"] == "Resolvido")
        & (df["nota_num"] == 5)
        & ~df["resposta"].str.contains(ATTACHMENT_RE, case=False, regex=True)
    )
    rows = []
    for row in df[keep].itertuples(index=False):
        resposta, relato = mask_names(row.resposta, row.relato)
        resposta = clean_response(resposta)
        if len(resposta.split()) < min_words:
            continue
        rows.append(
            {
                "id": row.id,
                "operadora": row.operadora,
                "split": row.split,
                "relato": normalize_whitespace(relato),
                "resposta": resposta,
            }
        )
    out = pd.DataFrame(rows, columns=["id", "operadora", "split", "relato", "resposta"])
    original = original_word_counts(out["resposta"].tolist(), min_repeats)
    return out[[n >= min_original_words for n in original]].reset_index(drop=True)


def to_chat_record(relato: str, resposta: str, **meta) -> dict:
    """Formato de chat (system/user/assistant) aceito pelo TRL/SFTTrainer."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": relato},
            {"role": "assistant", "content": resposta},
        ],
        **meta,
    }
