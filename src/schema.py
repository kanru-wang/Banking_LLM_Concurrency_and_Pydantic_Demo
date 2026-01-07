from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, model_validator


class Product(str, Enum):
    credit_card = "credit_card"
    debit_card = "debit_card"
    transaction_account = "transaction_account"
    savings_account = "savings_account"
    home_loan = "home_loan"
    personal_loan = "personal_loan"
    term_deposit = "term_deposit"
    internet_banking = "internet_banking"


class IssueCategory(str, Enum):
    login_access = "login_access"
    card_dispute = "card_dispute"
    card_declined = "card_declined"
    fee_question = "fee_question"
    interest_rate = "interest_rate"
    transfer_failed = "transfer_failed"
    suspected_fraud = "suspected_fraud"
    statement_request = "statement_request"
    repayment_issue = "repayment_issue"
    account_closure = "account_closure"


class Sentiment(str, Enum):
    calm = "calm"
    frustrated = "frustrated"
    angry = "angry"


class RecommendedAction(str, Enum):
    # Login / access
    reset_password = "reset_password"
    unlock_account = "unlock_account"
    check_2fa_device = "check_2fa_device"

    # Cards
    raise_dispute = "raise_dispute"
    unblock_card = "unblock_card"
    block_card_and_replace = "block_card_and_replace"
    block_card_immediately = "block_card_immediately"

    # Fees / rates
    refund_fee_review = "refund_fee_review"
    rate_review_request = "rate_review_request"
    explain_interest_and_options = "explain_interest_and_options"

    # Transfers / statements
    investigate_transfer = "investigate_transfer"
    retry_transfer_steps = "retry_transfer_steps"
    provide_statement = "provide_statement"
    resend_statement = "resend_statement"

    # Loans / repayments / account lifecycle
    repayment_plan_options = "repayment_plan_options"
    payment_deferral_request = "payment_deferral_request"
    close_account_process = "close_account_process"
    retention_offer_discuss = "retention_offer_discuss"

    # Fraud
    fraud_team_escalation = "fraud_team_escalation"


class EscalationTeam(str, Enum):
    none = "none"
    digital_banking = "digital_banking"
    cards = "cards"
    fraud = "fraud"
    loans = "loans"
    retention = "retention"


SummaryStr = Annotated[
    str,
    StringConstraints(
        min_length=20,
        max_length=160,
        strip_whitespace=True,
    ),
]

ShortDetailStr = Annotated[
    str,
    StringConstraints(
        min_length=5,
        max_length=120,
        strip_whitespace=True,
    ),
]

EvidenceStr = Annotated[
    str,
    StringConstraints(
        min_length=5,
        max_length=80,
        strip_whitespace=True,
    ),
]


class NextStep(BaseModel):
    """A small nested structure to make the output more 'schema-like'."""

    step: Annotated[
        str,
        StringConstraints(min_length=8, max_length=90, strip_whitespace=True),
    ] = Field(description="A concrete next step the bank or customer should take")

    owner: Annotated[
        str,
        StringConstraints(pattern=r"^(bank|customer)$"),
    ] = Field(description="Who owns this next step: bank or customer")


# One-to-many mapping
_ALLOWED_ACTIONS: dict[IssueCategory, set[RecommendedAction]] = {
    IssueCategory.login_access: {
        RecommendedAction.reset_password,
        RecommendedAction.unlock_account,
        RecommendedAction.check_2fa_device,
    },
    IssueCategory.card_dispute: {
        RecommendedAction.raise_dispute,
        RecommendedAction.provide_statement,
    },
    IssueCategory.card_declined: {
        RecommendedAction.unblock_card,
        RecommendedAction.block_card_and_replace,
    },
    IssueCategory.fee_question: {
        RecommendedAction.refund_fee_review,
        RecommendedAction.explain_interest_and_options,
    },
    IssueCategory.interest_rate: {
        RecommendedAction.explain_interest_and_options,
        RecommendedAction.rate_review_request,
    },
    IssueCategory.transfer_failed: {
        RecommendedAction.investigate_transfer,
        RecommendedAction.retry_transfer_steps,
    },
    IssueCategory.suspected_fraud: {
        RecommendedAction.fraud_team_escalation,
        RecommendedAction.block_card_immediately,
    },
    IssueCategory.statement_request: {
        RecommendedAction.provide_statement,
        RecommendedAction.resend_statement,
    },
    IssueCategory.repayment_issue: {
        RecommendedAction.repayment_plan_options,
        RecommendedAction.payment_deferral_request,
    },
    IssueCategory.account_closure: {
        RecommendedAction.close_account_process,
        RecommendedAction.retention_offer_discuss,
    },
}

# Many-to-many mapping:
# - A single issue can route to multiple teams depending on context.
# - A single team can handle multiple issue categories.
_ALLOWED_ESCALATION_TEAMS: dict[IssueCategory, set[EscalationTeam]] = {
    IssueCategory.login_access: {EscalationTeam.digital_banking},
    IssueCategory.transfer_failed: {EscalationTeam.digital_banking},
    IssueCategory.statement_request: {EscalationTeam.digital_banking, EscalationTeam.cards},
    IssueCategory.fee_question: {EscalationTeam.digital_banking},
    IssueCategory.interest_rate: {EscalationTeam.loans, EscalationTeam.digital_banking},
    IssueCategory.repayment_issue: {EscalationTeam.loans, EscalationTeam.retention},
    IssueCategory.account_closure: {EscalationTeam.retention, EscalationTeam.digital_banking},
    IssueCategory.card_dispute: {EscalationTeam.cards, EscalationTeam.fraud},
    IssueCategory.card_declined: {EscalationTeam.cards, EscalationTeam.fraud, EscalationTeam.digital_banking},
    IssueCategory.suspected_fraud: {EscalationTeam.fraud},
}


class ConversationTriage(BaseModel):
    """Structured output enforced by the API via JSON schema.

    This model is intentionally a bit 'non-trivial':
    - Enums + constrained strings/lists (via Annotated + StringConstraints / Field)
    - Nested model (NextStep)
    - Cross-field validation:
      * recommended_action must be compatible with issue_category (one-to-many mapping)
      * escalation_team must match requires_human and issue_category routing (many-to-many mapping)
    - Schema-friendly: avoids Optional by using explicit enum values like EscalationTeam.none
    """

    conversation_id: Annotated[
        str,
        StringConstraints(pattern=r"^conv_[0-9]{3}$"),
    ] = Field(description="Conversation id like conv_001")

    product: Product
    issue_category: IssueCategory

    card_last4: Annotated[
        str,
        StringConstraints(pattern=r"^(?:[0-9]{4}|NA)$"),
    ] = Field(description="Last 4 digits of card if mentioned, else 'NA'")

    urgency: Annotated[int, Field(ge=1, le=5)]
    sentiment: Sentiment

    issue_detail: ShortDetailStr
    summary: SummaryStr

    recommended_action: RecommendedAction

    requires_human: bool = Field(
        description="True if the conversation should be escalated to a human team",
    )
    escalation_team: EscalationTeam = Field(
        default=EscalationTeam.none,
        description="If requires_human=true, choose the team to handle escalation. Otherwise use 'none'.",
    )

    pii_present: bool = Field(
        description="True if the conversation contains personally identifying info (address, DOB, etc.)",
    )

    evidence_snippets: Annotated[list[EvidenceStr], Field(min_length=1, max_length=3)]

    next_steps: Annotated[list[NextStep], Field(min_length=2, max_length=4)] = Field(
        description="Concrete next steps. Keep them short and actionable.",
    )

    @model_validator(mode="after")
    def validate_consistency(self) -> "ConversationTriage":
        # 1) recommended_action must be compatible with issue_category.
        allowed_actions = _ALLOWED_ACTIONS.get(self.issue_category, set())
        if self.recommended_action not in allowed_actions:
            allowed_str = ", ".join(sorted(a.value for a in allowed_actions))
            raise ValueError(
                "recommended_action must be compatible with issue_category. "
                f"Allowed for '{self.issue_category.value}': {allowed_str}"
            )

        # 2) requires_human <-> escalation_team.
        if self.requires_human and self.escalation_team == EscalationTeam.none:
            raise ValueError("requires_human=true must set escalation_team != 'none'")

        if not self.requires_human and self.escalation_team != EscalationTeam.none:
            raise ValueError("requires_human=false must set escalation_team='none'")

        # 3) issue_category -> escalation_team routing (many-to-many).
        if self.requires_human:
            allowed_teams = _ALLOWED_ESCALATION_TEAMS.get(self.issue_category, set())
            if self.escalation_team not in allowed_teams:
                allowed_str = ", ".join(sorted(t.value for t in allowed_teams))
                raise ValueError(
                    "escalation_team must be valid for issue_category when requires_human=true. "
                    f"Allowed for '{self.issue_category.value}': {allowed_str}"
                )

        # 4) A hard policy: suspected_fraud must escalate to fraud.
        if self.issue_category == IssueCategory.suspected_fraud:
            if not self.requires_human:
                raise ValueError("suspected_fraud must set requires_human=true")
            if self.escalation_team != EscalationTeam.fraud:
                raise ValueError("suspected_fraud must set escalation_team='fraud'")

        # 5) Light plausibility: urgency 5 + calm is unusual.
        if self.urgency >= 5 and self.sentiment == Sentiment.calm:
            raise ValueError("Urgency=5 is unlikely with calm sentiment")

        return self
