from __future__ import annotations

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    messages: list[dict[str, str]]


def generate_dummy_conversations(n: int, seed: int = 7) -> list[Conversation]:
    rng = Random(seed)

    templates = [
        (
            "credit_card",
            [
                ("customer", "Hi, my credit card was declined at Woolworths even though I have available limit."),
                ("agent", "Sorry to hear that. Did you receive any SMS about a block?"),
                ("customer", "Yes, I got a fraud alert and I replied NO. Card ends with {last4}."),
                ("agent", "Thanks. I'll block the card and arrange a replacement."),
            ],
        ),
        (
            "internet_banking",
            [
                ("customer", "I can't log in to internet banking. It says my password is incorrect."),
                ("agent", "Have you tried resetting your password?"),
                ("customer", "Reset link never arrives. Also my app keeps looping."),
                ("agent", "Let's verify and resend, then try a password reset."),
            ],
        ),
        (
            "transaction_account",
            [
                ("customer", "I tried to transfer $500 to my landlord but it failed and now it's pending."),
                ("agent", "Do you see an error code or just pending?"),
                ("customer", "Just pending since this morning, I'm worried it will bounce."),
                ("agent", "We'll investigate the transfer and confirm where the funds are."),
            ],
        ),
        (
            "credit_card",
            [
                ("customer", "There is a charge I don't recognize on my statement: $79.99 'STREAM+'."),
                ("agent", "We can lodge a dispute. Is the card with you?"),
                ("customer", "Yes. I never subscribed to that. Card ends with {last4}."),
                ("agent", "Ok, I'll raise a dispute and issue a new card."),
            ],
        ),
        (
            "savings_account",
            [
                ("customer", "Why did you charge a monthly account fee? I thought this account is fee-free."),
                ("agent", "It can be fee-free if you meet the deposit condition."),
                ("customer", "I did deposit salary but it was 2 days late."),
                ("agent", "I'll check and request a fee review."),
            ],
        ),
        (
            "home_loan",
            [
                ("customer", "My home loan interest rate increased again. Can you explain why?"),
                ("agent", "Rates can move with market changes. Do you want to discuss refinancing options?"),
                ("customer", "Yes, also what is the discharge fee if I switch?"),
                ("agent", "I'll explain the interest changes and the options."),
            ],
        ),
        (
            "personal_loan",
            [
                ("customer", "I'm struggling to make my personal loan repayment this month."),
                ("agent", "We can look at hardship options."),
                ("customer", "I lost my job recently, I need a short repayment pause."),
                ("agent", "Let's discuss repayment plan options."),
            ],
        ),
        (
            "transaction_account",
            [
                ("customer", "I'd like to close my transaction account. What's the process?"),
                ("agent", "Sure. We'll make sure the balance is zero and no pending payments."),
                ("customer", "Ok, I also need to move direct debits."),
                ("agent", "I'll guide you through the account closure process."),
            ],
        ),
    ]

    conversations = []
    for i in range(n):
        product, turns = rng.choice(templates)
        last4 = str(rng.randint(1000, 9999))
        msgs = []
        for role, text in turns:
            msgs.append({"role": role, "content": text.format(last4=last4)})
        conversation_id = f"conv_{i + 1:03d}"
        conversations.append(
            Conversation(
                conversation_id=conversation_id,
                messages=msgs,
            )
        )
    return conversations
