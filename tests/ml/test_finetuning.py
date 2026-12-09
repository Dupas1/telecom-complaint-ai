import pandas as pd

from src.ml.finetuning import (
    AGENT,
    CLIENT,
    SYSTEM_PROMPT,
    clean_response,
    mask_names,
    original_word_counts,
    select_pairs,
    to_chat_record,
)


# ---------- clean_response ----------
def test_removes_rating_pleas_but_keeps_content():
    txt = (
        "Anulei a cobrança de R$ 80,85 da sua linha. "
        "Contamos com sua NOTA 5 para o atendimento que me ajuda com metas. "
        "Sua opinião é fundamental para o feedback do meu trabalho."
    )
    out = clean_response(txt)
    assert "Anulei a cobrança" in out
    assert "nota" not in out.lower() and "feedback" not in out.lower()


def test_removes_campaign_style_pleas():
    # Caso real que escapou na 1ª versão.
    txt = (
        "Eu resolvi a sua demanda? SIM, há algo mais que eu possa ajudar? NÃO. "
        "basta marcar a demanda como RESOLVIDA e atribuir uma nota ao meu atendimento. "
        "Estou participando de uma campanha para folgar no feriado e para isso conto com sua!\n"
        "Me ajuda?"
    )
    # Pode sobrar um "NÃO." solto; o filtro de min_words descarta o par.
    assert len(clean_response(txt).split()) <= 2


def test_removes_indirect_pleas():
    txt = (
        "O site pede para avaliar o atendimento recebido. "
        "Lembrando que a nota dada no site é para o meu atendimento. "
        "Isso me ajuda muito. "
        "Não finalize a reclamação avaliando atendimento. "
        "essa nota é para mim, Sofia."
    )
    assert clean_response(txt) == ""


def test_keeps_nota_fiscal_and_nota_de_credito():
    txt = "Enviei a nota fiscal corrigida. Gerei uma Nota de Crédito de R$ 10."
    assert clean_response(txt) == txt


def test_removes_letter_header_lines():
    txt = (
        "Rio de Janeiro, 26 de dezembro de 2022.\n"
        "CPF/CNPJ DO CLIENTE: XXX.XXX.XXX-XX\n"
        "Protocolo TIM: XXX.XXX.XXX-XX23\n"
        "Corrigimos o valor do plano."
    )
    assert clean_response(txt) == "Corrigimos o valor do plano."


def test_collapses_blank_lines_and_spaces():
    txt = "Bom dia.   \n \n\n\n  Ajustei a fatura.  "
    assert clean_response(txt) == "Bom dia.\n\nAjustei a fatura."


# ---------- mask_names ----------
def test_masks_client_after_greeting_everywhere():
    resp, rel = mask_names("Prezado: Lucas\nLucas, anulei a cobrança.", "Sou cliente Lucas.")
    assert "Lucas" not in resp and "Lucas" not in rel
    assert resp.startswith(f"Prezado: {CLIENT}")


def test_masks_full_uppercase_name_from_header():
    resp, _ = mask_names(
        "Nome do cliente: JOSE ALMEIDA DE SOUZA\nJOSE ALMEIDA DE SOUZA tudo bem?", ""
    )
    assert "JOSE" not in resp and "SOUZA" not in resp


def test_masks_name_before_comma_and_greeting():
    # Caso real que escapou na 1ª versão: "Beatriz, bom dia!"
    resp, _ = mask_names("Beatriz, bom dia!\nBeatriz, ajustei a fatura.", "")
    assert "Beatriz" not in resp and resp.startswith(f"{CLIENT}, bom dia!")


def test_masks_name_after_title():
    resp, _ = mask_names("Bom dia Sr Rui,\nAri, ajustei.", "")
    assert "Rui" not in resp and "Sr" in resp


def test_masks_agent_self_intro_and_uppercase_alone_line():
    resp, _ = mask_names("Bom dia, me chamo Sofia.\nMARIA SANTOS,\nConforme falamos.", "")
    assert "Sofia" not in resp and AGENT in resp
    assert "MARIA" not in resp and "SANTOS" not in resp


def test_masks_name_after_title_anywhere():
    resp, _ = mask_names("Contatamos Sr (a). Pedro, no dia 06/01/2023. Falamos com a Sra. Ana.", "")
    assert "Pedro" not in resp and "Ana" not in resp
    assert "o senhor via whatsapp" in mask_names("atendi o senhor via whatsapp", "")[0]


def test_masks_lowercase_names_in_safe_contexts():
    resp, _ = mask_names("Olá marcos,\nRecebemos sua reclamação.", "")
    assert "marcos" not in resp
    resp, rel = mask_names("Carlos Pereira lima,\nApós análise...", "Sou Carlos Pereira lima.")
    assert "lima" not in resp and "Carlos" not in rel
    assert mask_names("Olá, tudo bem, sim,\nok", "")[0] == "Olá, tudo bem, sim,\nok"


def test_client_greeting_followed_by_agent_intro():
    resp, _ = mask_names("Boa tarde, senhor Tiago me chamo Sofia, e tratei a demanda.", "")
    assert resp == f"Boa tarde, senhor {CLIENT} me chamo {AGENT}, e tratei a demanda."


def test_line_start_word_with_comma_is_not_always_a_name():
    resp, _ = mask_names("Portanto, ajustei a fatura.", "")
    assert resp == "Portanto, ajustei a fatura."


def test_masks_agent_signature():
    resp, _ = mask_names("Ajustei.\nAtenciosamente, Helena - Relacionamento com cliente TIM", "")
    assert "Helena" not in resp and AGENT in resp
    assert "Relacionamento com cliente TIM" in resp  # nome da área fica


def test_masks_name_in_relato():
    _, rel = mask_names("", "Olá, meu nome é Ana Paula e fui cobrada.")
    assert "Ana" not in rel and "fui cobrada" in rel


def test_greeting_words_are_not_names():
    resp, _ = mask_names("Olá Boa Tarde! Tudo bem?", "")
    assert resp == "Olá Boa Tarde! Tudo bem?"


# ---------- select_pairs ----------
def _raw(**overrides):
    base = {
        "status": "Resolvido",
        "nota_num": 5.0,
        "relato": "Cobrança indevida.",
        "resposta": "Prezado: Lucas\n" + "Anulei a cobrança indevida da linha. " * 10,
        "operadora": "Tim",
        "split": "train",
        "id": "1",
    }
    base.update(overrides)
    return base


def test_select_pairs_filters_and_cleans():
    df = pd.DataFrame(
        [
            _raw(id="ok"),
            _raw(id="nao_resolvido", status="Não Resolvido"),
            _raw(id="nota4", nota_num=4.0),
            _raw(id="anexo", resposta="Veja a carta em anexo. " * 20),
            _raw(id="curta", resposta="Sua demanda foi atendida! Conto com sua nota 5."),
        ]
    )
    out = select_pairs(df, min_words=30)
    assert out["id"].tolist() == ["ok"]
    assert "Lucas" not in out["resposta"].iloc[0]


def test_original_word_counts_ignores_repeated_sentences():
    boiler = "Restou alguma dúvida? Atenciosamente, Equipe 1."
    texts = [
        boiler,
        boiler.replace("1", "2"),  # mesmo texto pronto, só muda número
        "Anulei a cobrança de R$ 10 da linha. " + boiler,
    ]
    counts = original_word_counts(texts, min_repeats=2)
    assert counts[0] == 0 and counts[1] == 0
    assert counts[2] == len("Anulei a cobrança de R$ 10 da linha.".split())


def test_select_pairs_drops_boilerplate_only_responses():
    boiler = (
        "Restou alguma dúvida sobre as informações prestadas? " * 3 + "Fico à disposição sempre."
    )
    df = pd.DataFrame(
        [_raw(id=f"b{i}", resposta=boiler) for i in range(3)]
        + [_raw(id="ok", resposta=boiler + " Anulei a cobrança indevida da sua linha hoje. " * 3)]
    )
    out = select_pairs(df, min_words=10, min_original_words=10, min_repeats=3)
    assert out["id"].tolist() == ["ok"]


def test_to_chat_record_format():
    rec = to_chat_record("relato x", "resposta y")
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert rec["messages"][0]["content"] == SYSTEM_PROMPT
    assert rec["messages"][1]["content"] == "relato x"
    assert rec["messages"][2]["content"] == "resposta y"
