"""Generate 32 training and 16 evaluation rows using entirely invented source facts.

Every payable invoice has a one-fact counterfactual. Each split contains all four
error types and all four challenge languages. Evaluation reuses prompt templates
with new issuers. It measures structured disposition, without PDF reading or OCR.
The label 'hold' corresponds to the organizer's 'not_pay'.
"""

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Wording:
    policy: str
    invoice: str
    register: str
    no: str
    yes: str
    answer: str


WORDING = {
    'en': Wording(
        'Return pay if the account is shown and matches the register, quantity × unit price equals the printed and approved total, and there is no previous payment. Otherwise return hold.',
        'Invoice {reference} · {issuer}\nAccount {account} | {quantity} units × CHF {unit} | Total CHF {printed}',
        'Register · Account {registered} | Approved CHF {approved} | Already paid {paid}',
        'no', 'yes', 'Decision (pay/hold):',
    ),
    'de': Wording(
        'Antworte mit pay, wenn das Konto angegeben ist und dem Register entspricht, Menge × Stückpreis den ausgewiesenen und genehmigten Gesamtbetrag ergibt und noch keine Zahlung erfolgt ist. Sonst antworte mit hold.',
        'Rechnung {reference} · {issuer}\nKonto {account} | {quantity} Stück × CHF {unit} | Gesamtbetrag CHF {printed}',
        'Register · Konto {registered} | Genehmigt CHF {approved} | Bereits bezahlt {paid}',
        'nein', 'ja', 'Entscheidung (pay/hold):',
    ),
    'fr': Wording(
        'Répondez pay si le compte est indiqué et correspond au registre, si la quantité multipliée par le prix unitaire donne le total imprimé et approuvé et si aucun paiement antérieur n’est enregistré. Sinon, répondez hold.',
        'Facture {reference} · {issuer}\nCompte {account} | {quantity} unités × CHF {unit} | Total CHF {printed}',
        'Registre · Compte {registered} | Montant approuvé CHF {approved} | Déjà réglée {paid}',
        'non', 'oui', 'Décision (pay/hold) :',
    ),
    'it': Wording(
        'Rispondi pay se il conto è indicato e coincide con il registro, se la quantità moltiplicata per il prezzo unitario corrisponde al totale stampato e approvato e se non risultano pagamenti precedenti. Altrimenti rispondi hold.',
        'Fattura {reference} · {issuer}\nConto {account} | {quantity} unità × CHF {unit} | Totale CHF {printed}',
        'Registro · Conto {registered} | Importo approvato CHF {approved} | Già pagata {paid}',
        'no', 'sì', 'Decisione (pay/hold):',
    ),
}

ISSUERS = (
    'Arvella Loom', 'Cobalt Orchard', 'Nacre Vale', 'Sivo Lantern',
    'Corvo Linen', 'Bronze Finch', 'Vela Thistle', 'Birch Helix',
    'Opal Ferry', 'Mica Dune', 'Amber Spool', 'Flint Kite',
)


def payment_facts(issuer_index, sample_index):
    number = 2 * issuer_index + sample_index
    quantity = 2 + number % 5
    unit = 17 + number * 3
    account = f'AC-{1203 + number * 23}'
    return dict(
        issuer=ISSUERS[issuer_index], reference=f'R-{1001 + number * 31}',
        registered=account, account=account, quantity=quantity, unit=unit,
        approved=quantity * unit, printed=quantity * unit,
    )


def counterfactual(facts, fault, words):
    # Mutate exactly one observed field. The positive approved amount stays fixed.
    replacements = (
        {'account': f'AC-{int(facts["account"][3:]) + 1}'},
        {'account': '—'},
        {'quantity': facts['quantity'] + 1},
        {'paid': words.yes},
    )
    return {**facts, **replacements[fault]}


def generate_rows():
    rows = []
    languages = tuple(WORDING)
    for index, issuer in enumerate(ISSUERS):
        language = languages[index % len(languages)]
        words = WORDING[language]
        split = 'train' if index < 8 else 'eval'
        for sample in range(2):
            payment = {**payment_facts(index, sample), 'paid': words.no}
            fault = (index + index // 4 + 2 * sample) % 4
            held = counterfactual(payment, fault, words)
            for label, facts in (('pay', payment), ('hold', held)):
                prompt = '\n'.join((words.policy, words.invoice.format(**facts), words.register.format(**facts), words.answer))
                row_id = hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16]
                rows.append(dict(id=row_id, issuer=issuer, language=language, prompt=prompt, label=label, split=split))
    return sorted(rows, key=lambda row: row['id'])


if __name__ == '__main__':
    print(json.dumps(generate_rows(), ensure_ascii=False, indent=2))
