from dataclasses import dataclass, field

BASE_RISK = {
    "Termination": "Low",
    "Confidentiality": "Low",
    "Limitation of Liability": "Medium",
    "Indemnification": "Medium",
    "Payment Terms": "Low",
    "Governing Law": "Low",
    "Non-Compete": "Medium",
    "Intellectual Property": "Low",
    "Data Protection": "Medium",
    "Force Majeure": "Low",
}

# Keywords that push a clause's risk UP a level (or straight to High),
# together with a short human-readable reason. Matching is case-insensitive
# substring matching, which is transparent and easy to extend.
ESCALATION_RULES = {
    "Limitation of Liability": [
        (["unlimited liability", "liability shall be unlimited", "uncapped"],
         "High", "Liability is uncapped / explicitly unlimited"),
        (["no limitation", "shall not apply"], "High",
         "Clause appears to remove standard liability protections"),
    ],
    "Indemnification": [
        (["without any monetary limit", "unlimited indemnification", "indefinitely"],
         "High", "Indemnification obligation is uncapped or open-ended"),
    ],
    "Non-Compete": [
        (["perpetually", "perpetual", "anywhere in the world", "not limited to any geographic"],
         "High", "Non-compete has no time or geographic limit"),
    ],
    "Data Protection": [
        (["without further notice", "disclaims all liability", "without appropriate safeguards"],
         "High", "Data can be shared/transferred with reduced accountability"),
    ],
    "Termination": [
        (["sole discretion", "without cause", "immediately"], "Medium",
         "One party can terminate unilaterally / with little notice"),
    ],
    "Confidentiality": [
        (["in perpetuity", "indefinitely"], "Medium",
         "Confidentiality obligation has no end date"),
    ],
    "Payment Terms": [
        (["penalty", "5%", "interest at a rate"], "Medium",
         "Clause imposes financial penalties for late payment"),
    ],
    "Intellectual Property": [
        (["including all future works", "no rights whatsoever"], "Medium",
         "IP assignment is unusually broad"),
    ],
}

# Keywords that push risk DOWN a level (protective / capped language).
DEESCALATION_RULES = {
    "Limitation of Liability": [
        (["capped at", "shall be capped", "total liability shall not exceed"],
         "Liability is explicitly capped"),
    ],
    "Indemnification": [
        (["capped at", "shall be capped"], "Indemnification obligation is capped"),
    ],
}

_LEVELS = {"Low": 0, "Medium": 1, "High": 2}
_LEVELS_REV = {v: k for k, v in _LEVELS.items()}


@dataclass
class RiskResult:
    risk_level: str
    reasons: list[str] = field(default_factory=list)


def assess_risk(category: str, clause_text: str) -> RiskResult:
    """
    Determine a transparent risk level for a clause given its predicted
    category. Returns the risk level plus the plain-English reasons that
    drove the decision, so the UI/risk report can show them to the user.
    """
    text_lower = clause_text.lower()
    level = _LEVELS.get(BASE_RISK.get(category, "Low"), 0)
    reasons: list[str] = []

    for keywords, escalate_to, reason in ESCALATION_RULES.get(category, []):
        if any(kw in text_lower for kw in keywords):
            escalate_level = _LEVELS[escalate_to]
            if escalate_level > level:
                level = escalate_level
            reasons.append(reason)

    for keywords, reason in DEESCALATION_RULES.get(category, []):
        if any(kw in text_lower for kw in keywords):
            if level > 0:
                level -= 1
            reasons.append(reason)

    if not reasons:
        reasons.append(f"Standard '{category}' clause with no unusual terms detected")

    return RiskResult(risk_level=_LEVELS_REV[level], reasons=reasons)
